// Standalone parity and timing test. Compile with the same flags as the service.
#include "../kernels/mini_blas_gemm.cu"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void check(int rc) {
    if (rc) {
        fprintf(stderr, "cuda error %d\n", rc);
        exit(1);
    }
}
template <class T> T *upload(const std::vector<T> &data) {
    T *p;
    size_t bytes = data.size() * sizeof(T);
    check(cudaMalloc(&p, bytes));
    check(cudaMemcpy(p, data.data(), bytes, cudaMemcpyHostToDevice));
    return p;
}
// Independent, one thread per output group reference (not timed).
__global__ void oracle(const float *g, const float *u, int8_t *result, float *sc, float *bias,
                       int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n)
        return;
    float peak = 0.f;
    for (int j = 0; j < 64; j++) {
        float a = g[i * 64 + j];
        float v = (a / (1.f + __expf(-a))) * u[i * 64 + j];
        peak = fmaxf(peak, fabsf(v));
    }
    float scale = peak * (1.f / 127.f), inv = peak > 0 ? 127.f / peak : 0.f;
    int sum = 0;
    for (int j = 0; j < 64; j++) {
        float a = g[i * 64 + j];
        float v = (a / (1.f + __expf(-a))) * u[i * 64 + j];
        int q = min(127, max(-127, __float2int_rn(v * inv)));
        result[i * 64 + (j / 8) * 8 + (j % 2) * 4 + (j % 8) / 2] = q;
        sum += q;
    }
    sc[i] = scale;
    bias[i] = -8.f * sum * scale;
}
static void run(int m, int n, int k) {
    std::mt19937 gen(23);
    int count = m * n, groups = count / 64;
    std::vector<unsigned char> weights(n * k / 2);
    std::vector<signed char> x(m * k);
    std::vector<unsigned short> scales(n * k / 64);
    std::vector<float> act(m * k / 64), bias(m * k / 64), out(count);
    for (auto &b : weights)
        b = gen() & 255;
    for (auto &b : x)
        b = int(gen() % 255) - 127;
    for (auto &b : scales)
        b = 0x3c00 + (gen() % 128);
    for (int i = 0; i < m * k / 64; i++) {
        int sum = 0;
        for (int j = 0; j < 64; j++)
            sum += x[i * 64 + j];
        act[i] = (i < k / 64) ? 0.f : 0.0007f;
        bias[i] = -8 * sum * act[i];
    }
    auto a = upload(x);
    auto gw = upload(weights);
    auto gs = upload(scales);
    for (auto &b : weights)
        b ^= 0xb3;
    for (auto &b : scales)
        b += 64;
    auto uw = upload(weights);
    auto us = upload(scales);
    auto as = upload(act);
    auto b = upload(bias);
    auto g = upload(out);
    auto u = upload(out);
    auto ref = upload(out);
    auto fused = upload(out);
    unsigned short *packed;
    check(cudaMalloc(&packed, scales.size() * 4));
    check(oktin_pack_ffn_scales(gs, us, packed, n, k, nullptr));
    auto proj = [&]() {
        check(oktin_mini_blas_q4_dp4a_prefill(gw, gs, a, as, b, g, m, n, k, nullptr));
        check(oktin_mini_blas_q4_dp4a_prefill(uw, us, a, as, b, u, m, n, k, nullptr));
    };
    auto pair = [&]() {
        check(oktin_fused_ffn_q4(gw, uw, packed, a, as, b, fused, fused + count / 4,
                                 fused + count / 4 + groups, m, n, k, nullptr));
    };
    proj();
    oracle<<<(groups + 127) / 128, 128>>>(g, u, (int8_t *)ref, ref + count / 4,
                                          ref + count / 4 + groups, groups);
    pair();
    size_t bytes = count + groups * 8;
    std::vector<unsigned char> y(bytes), z(bytes);
    check(cudaMemcpy(y.data(), ref, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(z.data(), fused, bytes, cudaMemcpyDeviceToHost));
    if (y != z) {
        size_t bad = 0;
        while (y[bad] == z[bad])
            bad++;
        fprintf(stderr, "Mismatch %d x %d x %d at %zu: %u != %u\n", m, n, k, bad, y[bad], z[bad]);
        exit(3);
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    auto bench = [&](auto f) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 4; i++)
            f();
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        return ms / 4;
    };
    float before = bench(proj), after = bench(pair);
    printf("%dx%dx%d exact, projections alone %.4f ms, full fused %.4f ms\n", m, n, k, before,
           after);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    for (void *p : std::vector<void *>{a, gw, gs, uw, us, as, b, g, u, ref, fused, packed})
        check(cudaFree(p));
}
int main() {
    run(128, 128, 64);
    run(193, 320, 192);
    run(901, 6144, 2048);
    run(1152, 12288, 4096);
}
