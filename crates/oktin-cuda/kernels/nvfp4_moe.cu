// Decode path for the routed MLP of Qwen4 MoE. Keep ModelOpt weights
// packed, and accumulate in FP32. Routing and the BF16 shared expert are external.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int warps = 4;
struct Matrix {
    const uint8_t *weight;  // [out, in / 2], low nibble first
    const uint8_t *scales;  // [out, in / 16], E4M3FN
    float scale2;
};
struct Expert {
    Matrix gate, up, down;
};
static_assert(sizeof(Matrix) == 24 && sizeof(Expert) == 72, "NVFP4 ABI requires 64-bit pointers");

__device__ __forceinline__ float e4m3(uint8_t b) {
    unsigned code = b & 127;
    if (code == 127) return __uint_as_float(0x7fc00000u);
    float v = code < 8 ? code * (1.0f / 512.0f)
                       : __uint_as_float((120u << 23) + (code << 20));
    return (b & 128) ? -v : v;
}

// Map packed E2M1 nibbles to twice their magnitude in parallel.
// Byte permute selects one of eight magnitudes per nibble.
__device__ __forceinline__ uint32_t magnitudes(uint32_t codes) {
    return __byte_perm(0x03020100u, 0x0c080604u, codes & 0x7777);
}

template <int Pitch = 1>
__device__ __forceinline__ float group_dot(const Matrix &m, int group, const float4 *x) {
    const uint2 w = reinterpret_cast<const uint2 *>(m.weight)[group];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = x[i * Pitch];
        const unsigned codes = (i < 2 ? w.x : w.y) >> (16 * (i & 1));
        const unsigned mag = magnitudes(codes);
        const float u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned sign = (codes << (28 - 4 * j)) & 0x80000000u;
            sum = fmaf(__uint_as_float(__float_as_uint(u[j]) ^ sign), float((mag >> (8 * j)) & 255), sum);
        }
    }
    return sum * (0.5f * e4m3(m.scales[group]));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

struct Batch {
    const Expert *experts;
    const float *x;
    const int *ids;
    const float *weights;
    float *scratch, *out;
    int count, topk, hidden, middle;
};

// A warp computes a row, lane j uses four float4s from quantization group j.
// Stage 512 inputs as four planes. Eight consecutive float4 stores touch
// all 32 banks once: the extra two vectors per plane shift the bank by 8.
constexpr int pitch = 34, staged_warps = 8;
struct Tile {
    float4 v[4 * pitch];
    __device__ __forceinline__ void load(const float *ptr, int i) {
        v[(i & 3) * pitch + (i >> 2)] = reinterpret_cast<const float4 *>(ptr)[i];
    }
};

// Specialize hot shapes, but keep the same math for other ModelOpt widths.
// Every warp covers one row. A short last group of lanes contributes zero.
template <int H, int M, bool Stage = false>
__global__ void gate_up(Batch p) {
    const int hidden = H ? H : p.hidden, middle = M ? M : p.middle;
    constexpr int rows = Stage ? staged_warps : warps;
    const int row = blockIdx.x * rows + threadIdx.y;
    const int token = blockIdx.y, route = token * p.topk + blockIdx.z;
    const int id = p.ids[route];
    if (unsigned(id) >= unsigned(p.count)) return;
    const float *input = p.x + size_t(token) * hidden;
    __shared__ Tile tile[4];
    if constexpr (Stage) {
        static_assert(H == 2048 && M == 512);
        // All eight warps have the same route, so the early return is uniform.
        for (int i = 32 * threadIdx.y + threadIdx.x; i < 512; i += 32 * staged_warps)
            tile[i / 128].load(input + (i / 128) * 512, i % 128);
        __syncthreads();
    }
    const Expert &e = p.experts[id];
    float gate = 0.f, up = 0.f;
    const int stride = hidden / 16;
#pragma unroll 4
    for (int col = threadIdx.x, t = 0; col < stride; col += 32, ++t) {
        const int group = row * stride + col;
        constexpr int step = Stage ? pitch : 1;
        const float4 *v = Stage ? tile[t].v + threadIdx.x
                                : reinterpret_cast<const float4 *>(input + 16 * col);
        gate += group_dot<step>(e.gate, group, v);
        up += group_dot<step>(e.up, group, v);
    }
    gate = warp_sum(gate) * e.gate.scale2;
    up = warp_sum(up) * e.up.scale2;
    if (threadIdx.x == 0)
        p.scratch[size_t(route) * middle + row] = (gate / (1.f + expf(-gate))) * up;
}

// A masked route never reads scratch. Accumulate in route order without atomics.
template <int H, int M>
__global__ void down_sum(Batch p) {
    const int hidden = H ? H : p.hidden, middle = M ? M : p.middle;
    const int row = blockIdx.x * warps + threadIdx.y;
    const int token = blockIdx.y, topk = p.topk;
    float sum = 0.f;
    for (int i = 0; i < topk; ++i) {
        const int route = token * topk + i;
        const int id = p.ids[route];
        if (unsigned(id) >= unsigned(p.count)) continue;
        const Matrix &down = p.experts[id].down;
        const float *v = p.scratch + size_t(route) * middle;
        const int stride = middle / 16;
        float partial = 0.f;
        for (int col = threadIdx.x; col < stride; col += 32)
            partial += group_dot(down, row * stride + col, reinterpret_cast<const float4 *>(v + 16 * col));
        sum = fmaf(partial, p.weights[route] * down.scale2, sum);
    }
    sum = warp_sum(sum);
    if (threadIdx.x == 0) p.out[size_t(token) * hidden + row] = sum;
}

// Each warp stages one route, then consumes all eight routes for its row.
// Fetch descriptors concurrently before the loop to break the dependence
// from ids -> expert table -> weight address on every row.
__global__ void down_staged(Batch p) {
    __shared__ Tile tile[8];
    __shared__ Matrix projection[8];
    const int lane = threadIdx.x, warp = threadIdx.y, token = blockIdx.y;
    const int route = 8 * token + warp;
    const int id = p.ids[route];
    if (unsigned(id) < unsigned(p.count)) {
        const float *input = p.scratch + size_t(route) * 512;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            tile[warp].load(input, 32 * i + lane);
        if (lane == 0) {
            Matrix m = p.experts[id].down;
            m.scale2 *= p.weights[route];
            projection[warp] = m;
        }
    } else if (lane == 0) {
        projection[warp].weight = nullptr;
    }
    __syncthreads();

    const int row = blockIdx.x * staged_warps + warp;
    float sum = 0.f;
#pragma unroll 2
    for (int i = 0; i < 8; ++i) {
        const Matrix &m = projection[i];
        if (!m.weight) continue;
        const float partial = group_dot<pitch>(m, row * 32 + lane, tile[i].v + lane);
        sum = fmaf(partial, m.scale2, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) p.out[size_t(token) * 2048 + row] = sum;
}

template <int H, int M, bool Stage = false>
int launch(Batch p, int tokens, cudaStream_t s) {
    constexpr int rows = Stage ? staged_warps : warps;
    const dim3 block(32, rows);
    gate_up<H, M, Stage><<<dim3(p.middle / rows, tokens, p.topk), block, 0, s>>>(p);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return int(err);
    if constexpr (Stage)
        down_staged<<<dim3(2048 / rows, tokens), block, 0, s>>>(p);
    else
        down_sum<H, M><<<dim3(p.hidden / rows, tokens), block, 0, s>>>(p);
    return int(cudaGetLastError());
}

bool width_ok(int n) { return n >= 16 && n <= 32768 && n % 16 == 0; }
} // namespace

extern "C" int oktin_nvfp4_moe_decode(const void *table, int count, const float *x,
                                      const int *ids, const float *weights, float *scratch,
                                      float *out, int tokens, int topk, int hidden,
                                      int middle, void *stream) {
    if (!table || !x || !ids || !weights || !scratch || !out ||
        (uintptr_t(x) | uintptr_t(scratch)) % alignof(float4) ||
        (uintptr_t(out) | uintptr_t(weights) | uintptr_t(ids)) % 4 ||
        uintptr_t(table) % alignof(Expert) ||
        count < 1 || count > 4096 || tokens < 1 || tokens > 65535 ||
        topk < 1 || topk > 32 || !width_ok(hidden) || !width_ok(middle))
        return int(cudaErrorInvalidValue);
    Batch p{static_cast<const Expert *>(table), x, ids, weights, scratch, out,
            count, topk, hidden, middle};
    auto s = static_cast<cudaStream_t>(stream);
    if (hidden == 2048 && middle == 512 && topk == 8)
        return launch<2048, 512, true>(p, tokens, s);
    if (hidden == 2048 && middle == 512)
        return launch<2048, 512>(p, tokens, s);
    return launch<0, 0>(p, tokens, s);
}
