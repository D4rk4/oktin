// Run on a CUDA host: nvcc -O2 -arch=sm_80 tests/paged_attention.cu -o /tmp/paged_attention && /tmp/paged_attention
// Mixed prefill/decode rows use fragmented, non-overlapping physical pages.
#include "../kernels/oktin_kernels.cu"
#include <cassert>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>

template <class T> T* upload(const std::vector<T>& values) {
    T* ptr = nullptr;
    assert(cudaMalloc(&ptr, values.size() * sizeof(T)) == cudaSuccess);
    assert(cudaMemcpy(ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
    return ptr;
}

static void test_mode(int mode) {
    constexpr int rows = 5, heads = 2, kv_heads = 1, dim = 64, block_size = 2, slots = 8;
    // Sequence 0 uses pages 2, 0; sequence 1 uses pages 3, 1.
    std::vector<int> positions{0, 1, 2, 0, 1}, seqs{0, 0, 0, 1, 1};
    std::vector<int> physical_slots{4, 5, 0, 6, 7}, offsets{0, 2, 4}, pages{2, 0, 3, 1};
    std::vector<float> q(rows * heads * dim, 1.0f), k(rows * kv_heads * dim, 0.0f);
    std::vector<float> v(rows * kv_heads * dim), freq(dim / 2, 0.25f), result(q.size());
    const float values[] = {1, 3, 5, 11, 13};
    for (int row = 0; row < rows; ++row)
        for (int d = 0; d < dim; ++d) v[row * dim + d] = values[row];
    auto dq = upload(q); auto dk = upload(k); auto dv = upload(v); auto df = upload(freq);
    auto dp = upload(positions); auto ds = upload(physical_slots); auto dseq = upload(seqs);
    auto doff = upload(offsets); auto dpages = upload(pages); auto dout = upload(result);
    void *kc, *vc; float *ks, *vs;
    assert(cudaMalloc(&kc, slots * dim * 2) == cudaSuccess);
    assert(cudaMalloc(&vc, slots * dim * 2) == cudaSuccess);
    assert(cudaMalloc(&ks, slots * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&vs, slots * sizeof(float)) == cudaSuccess);
    assert(cudaMemset(kc, 0x7f, slots * dim * 2) == cudaSuccess);
    assert(cudaMemset(vc, 0x7f, slots * dim * 2) == cudaSuccess);
    assert(oktin_rope_kv_append_paged(dq, dk, dv, kc, vc, ks, vs, df, dp, ds, rows,
        heads, kv_heads, dim, 0, nullptr, nullptr, 1e-5f, mode) == 0);
    assert(oktin_gqa_attention_kv_paged(dq, kc, vc, ks, vs, dout, dp, dseq, doff,
        dpages, block_size, rows, heads, kv_heads, dim, 0.125f, mode) == 0);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaMemcpy(result.data(), dout, result.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const float expected[] = {1, 2, 3, 11, 12};
    for (int row = 0; row < rows; ++row) for (int h = 0; h < heads; ++h)
        for (int d = 0; d < dim; ++d) {
            float got = result[(row * heads + h) * dim + d];
            if (!std::isfinite(got) || std::fabs(got - expected[row]) > 0.05f) {
                std::fprintf(stderr, "mode=%d row=%d head=%d d=%d got=%f expected=%f\n", mode, row, h, d, got, expected[row]);
                std::abort();
            }
        }
    // Confirm per-row RoPE positions differ even though the query vectors start equal.
    assert(cudaMemcpy(q.data(), dq, q.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int row = 0; row < rows; ++row) {
        float a = positions[row] * 0.25f;
        assert(std::fabs(q[row * heads * dim] - (std::cos(a) - std::sin(a))) < 1e-4f);
        assert(std::fabs(q[row * heads * dim + dim / 2] - (std::cos(a) + std::sin(a))) < 1e-4f);
    }
    for (void* p : std::vector<void*>{dq,dk,dv,df,dp,ds,dseq,doff,dpages,dout,kc,vc,ks,vs}) assert(cudaFree(p) == cudaSuccess);
}

static float cpu_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    bits &= 0xffff0000U;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static void cpu_rope(float* data, int dim, int rotary, int position, const std::vector<float>& freq) {
    for (int d = 0; d < rotary / 2; ++d) {
        const float angle = position * freq[d];
        const float x = data[d], y = data[d + rotary / 2];
        data[d] = x * std::cos(angle) - y * std::sin(angle);
        data[d + rotary / 2] = y * std::cos(angle) + x * std::sin(angle);
    }
}

static void cpu_quantize(std::vector<float>& values, int base, int dim, int max_quant, int min_quant) {
    float maximum = 0.0f;
    for (int d = 0; d < dim; ++d) maximum = std::max(maximum, std::fabs(values[base + d]));
    if (maximum == 0.0f) return;
    const float inv = max_quant / maximum, scale = maximum / max_quant;
    for (int d = 0; d < dim; ++d) {
        const int q = std::max(min_quant, std::min(max_quant, (int)std::nearbyint(values[base + d] * inv)));
        values[base + d] = q * scale;
    }
}

// Independent CPU reference: nonzero Q/K, partial RoPE, per-head KV quantization,
// stable softmax, fragmented page tables and different query positions.
static void test_nonzero_mode(int mode) {
    constexpr int rows = 5, heads = 2, dim = 64, rotary = 32, block_size = 2, slots = 8;
    const std::vector<int> positions{0, 1, 2, 0, 1}, seqs{0, 0, 0, 1, 1};
    const std::vector<int> physical_slots{4, 5, 0, 6, 7}, offsets{0, 2, 4}, pages{2, 0, 3, 1};
    std::vector<float> q(rows * heads * dim), k(rows * dim), v(rows * dim), freq(dim / 2), out(q.size());
    for (int d = 0; d < dim / 2; ++d)
        freq[d] = d < rotary / 2 ? std::pow(10000.0f, -2.0f * d / rotary) : 0.0f;
    for (int row = 0; row < rows; ++row) {
        for (int h = 0; h < heads; ++h)
            for (int d = 0; d < dim; ++d)
                q[(row * heads + h) * dim + d] = ((d * 7 + row * 11 + h * 13) % 31 - 15) * 0.07f;
        for (int d = 0; d < dim; ++d) {
            k[row * dim + d] = ((d * 5 + row * 7) % 29 - 14) * 0.08f;
            v[row * dim + d] = ((d * 3 + row * 17) % 37 - 18) * 0.06f;
        }
    }
    std::vector<float> qref = q, kref = k, vref = v;
    for (int row = 0; row < rows; ++row) {
        for (int h = 0; h < heads; ++h)
            cpu_rope(qref.data() + (row * heads + h) * dim, dim, rotary, positions[row], freq);
        cpu_rope(kref.data() + row * dim, dim, rotary, positions[row], freq);
        if (mode == 0) {
            for (int d = 0; d < dim; ++d) {
                kref[row * dim + d] = cpu_bf16(kref[row * dim + d]);
                vref[row * dim + d] = cpu_bf16(vref[row * dim + d]);
            }
        } else {
            cpu_quantize(kref, row * dim, dim, 127, -127);
            cpu_quantize(vref, row * dim, dim, mode == 1 ? 127 : 7, mode == 1 ? -127 : -8);
        }
    }
    auto dq = upload(q); auto dk = upload(k); auto dv = upload(v); auto df = upload(freq);
    auto dp = upload(positions); auto ds = upload(physical_slots); auto dseq = upload(seqs);
    auto doff = upload(offsets); auto dpages = upload(pages); auto dout = upload(out);
    void *kc, *vc; float *ks, *vs;
    assert(cudaMalloc(&kc, slots * dim * 2) == cudaSuccess);
    assert(cudaMalloc(&vc, slots * dim * 2) == cudaSuccess);
    assert(cudaMalloc(&ks, slots * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&vs, slots * sizeof(float)) == cudaSuccess);
    assert(cudaMemset(kc, 0x7f, slots * dim * 2) == cudaSuccess);
    assert(cudaMemset(vc, 0x7f, slots * dim * 2) == cudaSuccess);
    assert(oktin_rope_kv_append_paged(dq, dk, dv, kc, vc, ks, vs, df, dp, ds, rows,
        heads, 1, dim, rotary, nullptr, nullptr, 1e-5f, mode) == 0);
    assert(oktin_gqa_attention_kv_paged(dq, kc, vc, ks, vs, dout, dp, dseq, doff,
        dpages, block_size, rows, heads, 1, dim, 0.125f, mode) == 0);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    float nonuniform = 0.0f;
    for (int row = 0; row < rows; ++row) for (int h = 0; h < heads; ++h) {
        const int len = positions[row] + 1, base = seqs[row] == 0 ? 0 : 3;
        std::vector<float> scores(len);
        float max_score = -1e30f;
        for (int t = 0; t < len; ++t) {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d)
                dot += qref[(row * heads + h) * dim + d] * kref[(base + t) * dim + d];
            scores[t] = dot * 0.125f;
            max_score = std::max(max_score, scores[t]);
        }
        float denom = 0.0f;
        for (float& score : scores) { score = std::exp(score - max_score); denom += score; }
        for (int d = 0; d < dim; ++d) {
            float expected = 0.0f, uniform = 0.0f;
            for (int t = 0; t < len; ++t) {
                const float val = vref[(base + t) * dim + d];
                expected += (scores[t] / denom) * val;
                uniform += val / len;
            }
            nonuniform = std::max(nonuniform, std::fabs(expected - uniform));
            const float got = out[(row * heads + h) * dim + d];
            const float tolerance = mode == 0 ? 0.0005f : 0.003f;
            if (!std::isfinite(got) || std::fabs(got - expected) > tolerance) {
                std::fprintf(stderr, "nonzero mode=%d row=%d head=%d d=%d got=%g expected=%g\n", mode, row, h, d, got, expected);
                std::abort();
            }
        }
    }
    assert(nonuniform > 0.02f);  // A uniform-attention implementation must not pass.
    for (void* p : std::vector<void*>{dq,dk,dv,df,dp,ds,dseq,doff,dpages,dout,kc,vc,ks,vs}) assert(cudaFree(p) == cudaSuccess);
}

int main() {
    for (int mode = 0; mode < 3; ++mode) { test_mode(mode); test_nonzero_mode(mode); }
    std::puts("paged attention: fragmented pages, nonzero-score CPU parity, GQA and RoPE passed");
}
