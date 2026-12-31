#include "../resize.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(err));
        exit(2);
    }
}

// Independent scalar reference, vertical then horizontal as in image::resize.
template <class Read> float sample(int out, int n, int dst, Read read) {
    const float scale = float(n) / dst, factor = std::max(1.f, scale),
                center = (out + 0.5f) * scale;
    float sum = 0;
    std::vector<float> weights;
    int left = std::max(0, int(floorf(center - 2 * factor)));
    int right = std::min(n, int(ceilf(center + 2 * factor)));
    for (int i = left; i < right; i++) {
        float t = fabsf((i - (center - .5f)) / factor);
        float w = (t < 1   ? 9 * (t * t * t) - 15 * (t * t) + 6
                   : t < 2 ? -3 * (t * t * t) + 15 * (t * t) - 24 * t + 12
                           : 0) /
                  6;
        weights.push_back(w);
        sum += w;
    }
    float v = 0;
    for (int i = left; i < right; i++)
        v += read(i) * (weights[i - left] / sum);
    return v;
}
void test(int w, int h, int dw, int dh) {
    std::vector<unsigned char> input(w * h * 3), output(dw * dh * 3);
    for (int i = 0; i < w * h * 3; i++)
        input[i] = (31 * i + 5 * (i / 17)) % 253;
    unsigned char *src, *dst;
    float *vertical;
    check(cudaMalloc(&src, input.size()));
    check(cudaMalloc(&dst, output.size()));
    check(cudaMalloc(&vertical, w * dh * 3 * sizeof(float)));
    check(cudaMemcpy(src, input.data(), input.size(), cudaMemcpyHostToDevice));
    resize_rgb(src, w, h, dst, dw, dh, vertical, 0);
    check(cudaMemcpy(output.data(), dst, output.size(), cudaMemcpyDeviceToHost));
    int diff = 0;
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++)
            for (int c = 0; c < 3; c++) {
                float v = sample(x, w, dw, [&](int i) {
                    return sample(y, h, dh,
                                  [&](int j) { return float(input[(j * w + i) * 3 + c]); });
                });
                int expected = std::clamp(int(roundf(v)), 0, 255);
                if (output[(y * dw + x) * 3 + c] != expected)
                    diff++;
            }
    printf("%dx%d -> %dx%d: %d different bytes\n", w, h, dw, dh, diff);
    if (diff)
        exit(4);
    check(cudaFree(src));
    check(cudaFree(dst));
    check(cudaFree(vertical));
}
int main() {
    test(32, 32, 32, 32);
    test(27, 39, 67, 103);
    test(251, 170, 113, 97);
    test(96, 128, 63, 256);
}
