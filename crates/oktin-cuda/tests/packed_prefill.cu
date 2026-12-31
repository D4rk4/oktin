// Check K-lane permutation, odd final tiles and output addressing using the public dispatcher.
#include "../kernels/mini_blas_gemm.cu"
#include <cstdio>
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
void test(int m, int n, int k) {
    std::mt19937 gen(43);
    int groups = k / 64;
    std::vector<unsigned char> weights(n * k / 2);
    std::vector<signed char> x(m * k);
    std::vector<unsigned short> scales(n * groups);
    std::vector<float> act(m * groups), bias(m * groups), out(m * n);
    for (auto &b : weights)
        b = gen() & 255;
    for (auto &b : x)
        b = int(gen() % 255) - 127;
    for (int i = 0; i < n * groups; i++)
        scales[i] = 0x3f80 + ((i % 3) << 7);
    for (int i = 0; i < m * groups; i++) {
        int sum = 0;
        for (int j = 0; j < 64; j++)
            sum += x[i * 64 + j];
        act[i] = float(1 + (i % 3));
        bias[i] = -8 * sum * act[i];
    }
    auto a = upload(x);
    auto w = upload(weights);
    auto s = upload(scales);
    auto as = upload(act);
    auto b = upload(bias);
    auto y = upload(out);
    check(oktin_mini_blas_q4_dp4a_prefill(w, s, a, as, b, y, m, n, k, nullptr));
    check(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float expected = 0;
            for (int l = 0; l < k; l++) {
                int nibble = (weights[(j * k + l) / 2] >> (4 * (l % 2))) & 15;
                int p = i * k + (l / 8) * 8 + (l % 2) * 4 + (l % 8) / 2;
                expected += float((nibble - 8) * x[p]) * act[i * groups + l / 64] *
                            float(1 << ((j * groups + l / 64) % 3));
            }
            if (out[i * n + j] != expected) {
                fprintf(stderr, "mismatch %d,%d %.2f %.2f\n", i, j, out[i * n + j], expected);
                exit(3);
            }
        }
    printf("%dx%dx%d exact\n", m, n, k);
    for (void *p : std::vector<void *>{a, w, s, as, b, y})
        check(cudaFree(p));
}
int main() {
    test(47, 93, 128);
    test(128, 256, 64);
    test(193, 515, 192);
    test(768, 128, 256);
}
