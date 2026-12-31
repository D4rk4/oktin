// Single-token BF16 x[H], W[N,H] -> BF16 y[N]. One block per row.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int threads = 128;

// Each lane reads 16 BF16 elements. Keep the same reduction order on older GPUs.
__device__ __forceinline__ void load16(const uint32_t *p, uint32_t (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
    asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
          "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]) : "l"(p));
#else
#pragma unroll
    for (int j = 0; j < 8; j += 4)
        asm("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v[j]), "=r"(v[j+1]), "=r"(v[j+2]), "=r"(v[j+3]) : "l"(p + j));
#endif
}

template <int H>
__global__ void gemv(const uint32_t *__restrict__ x, const uint32_t *__restrict__ w,
                     __nv_bfloat16 *out) {
    constexpr int stride = H / 2;  // Two BF16 elements per word.
    const int tid = threadIdx.x;
    const uint32_t *row = w + size_t(blockIdx.x) * stride;
    float acc[4] = {};
#pragma unroll
    for (int base = 0; base < stride; base += threads * 8) {
        const int col = base + tid * 8;
        uint32_t a[8], b[8];
        load16(x + col, a);
        load16(row + col, b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Moving BF16 bits into the high halfword gives the exact FP32 value.
            float *s = &acc[2 * (i & 1)];
            s[0] = fmaf(__uint_as_float(b[i] << 16), __uint_as_float(a[i] << 16), s[0]);
            s[1] = fmaf(__uint_as_float(b[i] & 0xffff0000u), __uint_as_float(a[i] & 0xffff0000u), s[1]);
        }
    }
    float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    __shared__ float part[4];
    if (!(tid & 31)) part[tid / 32] = sum;
    __syncthreads();
    if (!tid) out[blockIdx.x] = __float2bfloat16_rn((part[0] + part[1]) + (part[2] + part[3]));
}
} // namespace

extern "C" int oktin_qwen4_gemv(const void *x, const void *w, void *out, int n, int h, void *stream) {
    if (!x || !w || !out || (uintptr_t(x) | uintptr_t(w)) % 32 || uintptr_t(out) % 2 ||
        n <= 0 || (h != 2048 && h != 4096))
        return int(cudaErrorInvalidValue);
    auto input = static_cast<const uint32_t *>(x);
    auto weights = static_cast<const uint32_t *>(w);
    auto result = static_cast<__nv_bfloat16 *>(out);
    auto s = static_cast<cudaStream_t>(stream);
    if (h == 2048)
        gemv<2048><<<n, threads, 0, s>>>(input, weights, result);
    else
        gemv<4096><<<n, threads, 0, s>>>(input, weights, result);
    return int(cudaGetLastError());
}
