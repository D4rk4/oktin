#pragma once
// Each block handles one 64-channel group of gate and up outputs.
// Gate and up weights retain their decode layout. The secondary scale plane
// is [K/64, N/64, 2, 64], so adjacent threads read adjacent scales.
static __global__ void pack_ffn_scales(const mini_bf16_t *gate, const mini_bf16_t *up,
                                       mini_bf16_t *dst, int n, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * groups)
        return;
    int row = i / groups, g = i % groups;
    size_t base = ((size_t)g * n + (row & ~63)) * 2 + (row & 63);
    dst[base] = gate[i];
    dst[base + 64] = up[i];
}

extern "C" int oktin_pack_ffn_scales(const void *gate, const void *up, void *dst, int n, int k,
                                     void *stream) {
    if (!gate || !up || !dst || k <= 0 || n <= 0 || k % 64 || n % 64 ||
        (size_t)n * (k / 64) > 0x7fffff00u)
        return (int)cudaErrorInvalidValue;
    pack_ffn_scales<<<(n * (k / 64) + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (const mini_bf16_t *)gate, (const mini_bf16_t *)up, (mini_bf16_t *)dst, n, k / 64);
    return (int)cudaGetLastError();
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void ffn_q8_epilogue(float (&acc)[2][4][4], float *exchange,
                                                       int m0, int n0, int m, int n, int2 *pairs,
                                                       float *scales, float *bias) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool gate = (warp & 2) == 0;
// The last MMA barrier releases 16 KiB of weight staging space.
// Use it first for gate outputs, then for SiLU(gate)*up.
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        if (gate == (pass == 0)) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = (warp >> 2) * 32 + i * 8 + lane / 4;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    int col = (warp & 1) * 32 + j * 8 + 2 * (lane % 4);
                    int off = row * 64 + (col ^ ((row & 3) * 8));
#pragma unroll
                    for (int t = 0; t < 2; t++) {
                        float v = acc[i / 2][j][2 * (i % 2) + t];
                        if (gate)
                            exchange[off + t] = v;
                        else {
                            float gv = exchange[off + t];
                            exchange[off + t] = (gv / (1.f + __expf(-gv))) * v;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int row = warp; row < 64 && row + m0 < m; row += 8) {
        int off = row * 64 + ((2 * lane) ^ ((row & 3) * 8));
        float a = exchange[off], b = exchange[off + 1];
        float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
        for (int i = 16; i; i /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
        float scale = peak * (1.f / 127.f), inv = peak > 0 ? 127.f / peak : 0.f;
        int qa = max(-127, min(127, __float2int_rn(a * inv)));
        int qb = max(-127, min(127, __float2int_rn(b * inv)));
        int sum = qa + qb;
#pragma unroll
        for (int i = 16; i; i /= 2)
            sum += __shfl_xor_sync(0xffffffff, sum, i);
        size_t group = ((size_t)(row + m0) * n + n0) / 64;
        if (!lane) {
            scales[group] = scale;
            bias[group] = -8.f * float(sum) * scale;
        }
        unsigned x = unsigned(qa) & 255, y = unsigned(qb) & 255;
        x |= __shfl_down_sync(0xffffffff, x, 1) << 8;
        y |= __shfl_down_sync(0xffffffff, y, 1) << 8;
        x |= __shfl_down_sync(0xffffffff, x, 2) << 16;
        y |= __shfl_down_sync(0xffffffff, y, 2) << 16;
        if (lane % 4 == 0)
            pairs[group * 8 + lane / 4] = make_int2(int(x), int(y));
    }
}
#endif
