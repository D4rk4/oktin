// Compare the two prefill geometries against the step-by-step recurrence.
// Build with nvcc -O3 --use_fast_math -std=c++17 -arch=sm_XXX tests/gdn.cu.
#define OKTIN_THOR_GDN
#include "../kernels/qwen4_gdn.cu"
#include <cstdio>
#include <cstring>
#include <random>
#include <cstdlib>

template <class T> T *buffer(size_t n) {
    T *p;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess)
        std::abort();
    return p;
}
template <int Heads> int compare() {
    constexpr int T = 513;
    constexpr int K = 16;
    constexpr int width = (2 * K + Heads) * 128;
    constexpr int size = Heads * 128 * 128;
    std::mt19937 gen(74113);
    auto *x = buffer<__nv_bfloat16>(width * T);
    auto *decay = buffer<float>(Heads * T);
    auto *beta = buffer<float>(Heads * T);
    auto *a = buffer<float>(size), *b = buffer<float>(size);
    auto *y = buffer<__nv_bfloat16>(T * Heads * 128), *z = buffer<__nv_bfloat16>(T * Heads * 128);
    for (int i = 0; i < width * T; i++)
        x[i] = __float2bfloat16_rn((int(gen() % 1024) - 512) / 512.f);
    for (int i = 0; i < Heads * T; i++) {
        decay[i] = 0.90f + float(gen() % 100) / 1000.f;
        beta[i] = float(gen() % 256) / 256.f;
    }
    for (int i = 0; i < size; i++)
        a[i] = b[i] = (int(gen() % 1024) - 512) / 1024.f;
    Gdn ref{x, decay, beta, a, y, T, K, Heads, 128};
    recurrent<128, false>
        <<<dim3(128 / (warps * rows), Heads), dim3(32, warps)>>>(ref, nullptr, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess)
        return 1;
    if (oktin_qwen4_gdn(x, decay, beta, b, z, T, K, Heads, 128, 128, nullptr) ||
        cudaDeviceSynchronize() != cudaSuccess)
        return 2;
    if (memcmp(y, z, T * Heads * 128 * sizeof(*y)) || memcmp(a, b, size * sizeof(float)))
        return 3;
    printf("%d heads: outputs and final states match bit for bit\n", Heads);
    cudaFree(a);
    cudaFree(b);
    cudaFree(x);
    cudaFree(y);
    cudaFree(z);
    cudaFree(beta);
    cudaFree(decay);
    return 0;
}
int main() {
    int rc = compare<32>();
    return rc ? rc : compare<48>();
}
