#include "../vision.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void check(int rc) {
    if (rc) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(cudaError_t(rc)));
        std::exit(2);
    }
}
__global__ void init(B *x, unsigned count, unsigned seed) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) {
        unsigned v = (i + seed) * 2654435761u;
        v ^= v >> 11;
        x[i] = B(float(int(v & 65535) - 32768) * (0.12f / 32768.f));
    }
}
static B *buf(int n, int seed) {
    B *x;
    check(cudaMalloc(&x, n * 2));
    init<<<(n + 255) / 256, 256>>>(x, n, seed);
    return x;
}
void run(int m, int n, int k, int activation, bool residual) {
    B *x = buf(m * k, 133), *w = buf(n * k, 555), *b = buf(n, 102), *ref = buf(m * n, 77),
      *out = buf(m * n, 77);
    auto launch = [&](bool old) {
        B *y = old ? ref : out;
        if (old)
            mm<wmma::col_major><<<dim3((n + 63) / 64, (m + 63) / 64), 128>>>(
                x, w, y, m, n, k, b, activation, residual ? y : nullptr);
        else
            tiled::launch(x, w, y, m, n, k, b, activation, residual ? y : nullptr, 0);
    };
    launch(true);
    launch(false);
    check(cudaDeviceSynchronize());
    std::vector<unsigned short> a(m * n), c(m * n);
    check(cudaMemcpy(a.data(), ref, m * n * 2, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.data(), out, m * n * 2, cudaMemcpyDeviceToHost));
    if (a != c) {
        fprintf(stderr, "BF16 mismatch for m=%d n=%d k=%d\n", m, n, k);
        exit(3);
    }
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    auto bench = [&](bool old) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 4; i++)
            launch(old);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        return ms / 4;
    };
    float old = bench(true);
    float fast = bench(false);
    printf("%d x %d x %d exact, WMMA %.3f ms tiled %.3f ms\n", m, n, k, old, fast);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    for (B *v : {x, w, b, ref, out})
        check(cudaFree(v));
}
int main() {
    run(64, 80, 48, 2, false);
    run(2080, 4608, 4608, 2, false);
    run(8128, 3456, 1152, 0, false);
    run(8128, 4304, 1152, 1, false);
    run(8128, 1152, 4304, 0, true);
    run(2048, 2560, 4096, 0, false);
}
