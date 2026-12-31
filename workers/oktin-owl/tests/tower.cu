// Shape integration test. Small irregular image, full-depth synthetic towers.
// Compare the four output planes of fused and reference attention; no model download.
#include "../vision.cu"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(int rc) {
    if (rc) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(cudaError_t(rc)));
        std::exit(2);
    }
}

__global__ void init_weights(B *w, int size) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= size)
        return;
    unsigned x = i + 137;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    w[i] = B(float(int(x & 65535) - 32768) * (0.01f / 32768.f));
}

static void test(VisionConfig cfg, B *matrix, B *norm, B *zeros) {
    constexpr int gh = 3, gw = 5;
    std::vector<unsigned char> img(gh * gw * 32 * 32 * 3);
    for (size_t i = 0; i < img.size(); ++i)
        img[i] = (17 * i + 3 * i / 31) % 251;
    unsigned char *input;
    check(cudaMalloc(&input, img.size()));
    check(cudaMemcpy(input, img.data(), img.size(), cudaMemcpyHostToDevice));
    // Check GPU layout, normalization and duplicate temporal slices against
    // a CPU traversal independent of the kernel's linear indexing.
    std::vector<B> packed(img.size() * 2);
    B *patches;
    check(cudaMalloc(&patches, packed.size() * sizeof(B)));
    pixels<<<gh * gw * 4, 256>>>(input, patches, gw);
    check(cudaMemcpy(packed.data(), patches, packed.size() * sizeof(B), cudaMemcpyDeviceToHost));
    check(cudaFree(patches));
    size_t cursor = 0;
    for (int y = 0; y < gh * 32; y += 32)
        for (int x = 0; x < gw * 32; x += 32)
            for (int dy : {0, 16})
                for (int dx : {0, 16})
                    for (int channel = 0; channel < 3; channel++)
                        for (int time = 0; time < 2; time++)
                            for (int py = 0; py < 16; py++)
                                for (int px = 0; px < 16; px++) {
                                    int offset =
                                        ((y + dy + py) * gw * 32 + x + dx + px) * 3 + channel;
                                    float expected = img[offset] * (2.f / 255.f) - 1.f;
                                    if (std::abs(float(packed[cursor++]) - expected) > 0.002f)
                                        std::exit(5);
                                }
    std::vector<const B *> weights{matrix, zeros, matrix};
    for (int i = 0; i < cfg.depth; ++i) {
        weights.insert(weights.end(), {norm, zeros, matrix, zeros, matrix, zeros, norm, zeros,
                                       matrix, zeros, matrix, zeros});
    }
    for (int i = 0; i < 4; i++)
        weights.insert(weights.end(), {norm, zeros, matrix, zeros, matrix, zeros});
    const int plane = gh * gw * cfg.projection;
    auto run = [&](int from) {
        cfg.flash_from = from;
        B *scratch;
        float *output;
        const size_t bytes = 4 * plane * sizeof(float);
        check(cudaMalloc(&scratch, owl_workspace(&cfg, gh, gw)));
        check(cudaMalloc(&output, bytes));
        check(cudaMemset(output, 255, bytes));
        check(owl_vision(weights.data(), input, gh, gw, scratch, output, &cfg));
        std::vector<float> result(4 * plane);
        check(cudaMemcpy(result.data(), output, bytes, cudaMemcpyDeviceToHost));
        check(cudaFree(output));
        check(cudaFree(scratch));
        return result;
    };
    auto ref = run(cfg.depth);
    for (int from : {17, 0}) {
        auto fast = run(from);
        printf("width=%d depth=%d projection=%d from=%d relative L2:", cfg.width, cfg.depth,
               cfg.projection, from);
        for (int p = 0; p < 4; p++) {
            double diff = 0, sq = 0;
            for (int i = p * plane; i < (p + 1) * plane; i++) {
                double delta = double(fast[i]) - ref[i];
                diff += delta * delta;
                sq += double(ref[i]) * ref[i];
            }
            double rel = std::sqrt(diff / sq);
            printf(" %.5f", rel);
            if (!(sq > 0 && rel < 0.08))
                std::exit(3);
        }
        puts("");
    }
    // The test grid has the same number of patches when transposed.
    // Keying by token count alone would reuse the wrong RoPE coordinates.
    cfg.flash_from = 0;
    float *planes;
    size_t plane_bytes = 4 * plane * sizeof(float);
    check(cudaMalloc(&planes, plane_bytes));
    VisionSession *runner = nullptr;
    check(owl_create(&runner, weights.data(), &cfg, planes));
    auto render = [&](int h, int w, int expected) {
        int hit = -1;
        check(owl_render(runner, img.data(), w * 32, h * 32, h, w, &hit));
        if (hit != expected)
            std::exit(6);
        std::vector<float> output(4 * plane);
        check(cudaMemcpy(output.data(), planes, plane_bytes, cudaMemcpyDeviceToHost));
        return output;
    };
    auto first = render(gh, gw, 0);
    if (first != run(0))
        std::exit(7);
    render(gw, gh, 0);
    for (auto &c : img)
        c = 255 - c;
    check(cudaMemcpy(input, img.data(), img.size(), cudaMemcpyHostToDevice));
    auto replay = render(gh, gw, 1);
    if (replay == first || replay != run(0))
        std::exit(8);
    owl_destroy(runner);
    check(cudaFree(planes));
    puts("capture, grid switch and changed-frame replay exact");
    check(cudaFree(input));
}
int main() {
    B *matrix, *norm, *zeros;
    const int count = 5120 * 4608;
    check(cudaMalloc(&matrix, 2 * count));
    init_weights<<<count / 256, 256>>>(matrix, count);
    std::vector<B> ones(5120, B(1.f));
    check(cudaMalloc(&norm, 10240));
    check(cudaMemcpy(norm, ones.data(), 10240, cudaMemcpyHostToDevice));
    check(cudaMalloc(&zeros, 10240));
    check(cudaMemset(zeros, 0, 10240));
    for (int projection : {2048, 2560})
        test({1024, 4096, 24, projection, {5, 11, 17}, 0}, matrix, norm, zeros);
    for (int projection : {2048, 4096, 5120})
        test({1152, 4304, 27, projection, {8, 16, 24}, 0}, matrix, norm, zeros);
    check(cudaFree(matrix));
    check(cudaFree(norm));
    check(cudaFree(zeros));
}
