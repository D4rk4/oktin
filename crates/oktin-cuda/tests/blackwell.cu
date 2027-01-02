// Standalone GPU check for the exact conversion used by the grouped MMA path.
// Build with nvcc -std=c++17 -arch=sm_XXX tests/blackwell.cu -o check.
#define OKTIN_NVFP4_PREFILL_MMA
#include "../kernels/nvfp4_moe.cu"
#include <cstdio>
#include <cstring>

__global__ void convert(unsigned *out) {
    unsigned code = threadIdx.x, scale = blockIdx.x;
    out[scale * 256 + code] = pair4(code, scale_pair(scale));
}

static unsigned reference(int code, float scale) {
    constexpr float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    float value = (code & 8 ? -scale : scale) * magnitudes[code & 7];
    unsigned bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits >> 16;
}

int main() {
    // All finite nonnegative E4M3FN scales, including zero and subnormals.
    unsigned *out = nullptr;
    if (cudaMallocManaged(&out, 127 * 256 * sizeof(unsigned)) != cudaSuccess)
        return 1;
    convert<<<127, 256>>>(out);
    if (cudaDeviceSynchronize() != cudaSuccess)
        return 2;
    for (int s = 0; s < 127; ++s) {
        float scale = s < 8 ? s / 512.f : ldexpf(1 + (s % 8) / 8.f, s / 8 - 7);
        for (int code = 0; code < 256; ++code) {
            unsigned expected = reference(code, scale) | (reference(code >> 4, scale) << 16);
            if (out[s * 256 + code] != expected) {
                fprintf(stderr, "scale=%d byte=%d got=%x expected=%x\n", s, code,
                        out[s * 256 + code], expected);
                return 3;
            }
        }
    }
    cudaFree(out);
    puts("32512 FP4 pairs matched BF16 reference bit for bit");
}
