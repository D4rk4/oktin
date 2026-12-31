// Validation independent of checkpoint weights. Exercise both head sizes,
// partial tiles, nonuniform logits, head separation and production grid lengths.
#include "../flash.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        cudaError_t e = (x);                                                                       \
        if (e != cudaSuccess) {                                                                    \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                                \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)
template <int D> void check(int n) {
    using B = __nv_bfloat16;
    constexpr int heads = 2;
    const int plane = heads * n * D;
    std::vector<B> input(3 * plane), output(plane);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> rand(-1.75f, 1.75f);
    for (auto &x : input)
        x = B(rand(rng));
    B *in, *out;
    CHECK(cudaMalloc(&in, 6 * plane));
    CHECK(cudaMalloc(&out, 2 * plane));
    CHECK(cudaMemcpy(in, input.data(), 6 * plane, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(out, 255, 2 * plane));
    qwen_vl::launch<D>(in, out, n, heads);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(output.data(), out, 2 * plane, cudaMemcpyDeviceToHost));
    CHECK(cudaFree(out));
    CHECK(cudaFree(in));
    for (auto x : output)
        if (!std::isfinite(float(x)))
            exit(3);
    double diff = 0, norm = 0;
    for (int h = 0; h < heads; h++)
        for (int i : {0, n / 2, n - 1}) {
            auto q = input.data() + h * n * D;
            std::vector<double> ref(D);
            double sum = 0;
            for (int j = 0; j < n; j++) {
                double s = 0;
                for (int d = 0; d < D; d++)
                    s += float(q[i * D + d]) * float(q[plane + j * D + d]);
                double a = std::exp(s / std::sqrt(double(D)));
                sum += a;
                for (int d = 0; d < D; d++)
                    ref[d] += a * float(q[2 * plane + j * D + d]);
            }
            for (int d = 0; d < D; d++) {
                double expected = ref[d] / sum;
                double error = float(output[(i * heads + h) * D + d]) - expected;
                diff += error * error;
                norm += expected * expected;
            }
        }
    double rel = std::sqrt(diff / norm);
    printf("D=%d n=%d relative_L2=%.6f\n", D, n, rel);
    if (!(rel < 0.008))
        exit(4);
}
int main() {
    for (int n : {1, 63, 64, 129, 8112, 8296, 8480}) {
        check<64>(n);
        check<72>(n);
    }
}
