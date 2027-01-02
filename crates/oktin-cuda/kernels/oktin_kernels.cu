#include "config_arch.cuh"
#include <atomic>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

// Portable BF16 <-> FP32 helpers: hardware intrinsics on Ampere+ (sm_80+),
// exact IEEE-754 bit conversion on Turing (sm_75) and earlier.
__device__ __forceinline__ float oktin_bf16_to_f32(__nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat162float(v);
#else
    uint16_t raw = *reinterpret_cast<const uint16_t*>(&v);
    return __uint_as_float((uint32_t)raw << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 oktin_f32_to_bf16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __float2bfloat16(v);
#else
    uint32_t bits = __float_as_uint(v);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint16_t raw;
    if (exp == 0xFFu) {
        raw = ((bits & 0x007FFFFFu) != 0u) ? ((uint16_t)(bits >> 16) | 0x0040u) : (uint16_t)(bits >> 16);
    } else {
        uint32_t lsb = (bits >> 16) & 1u;
        raw = (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
    }
    __nv_bfloat16 out;
    *reinterpret_cast<uint16_t*>(&out) = raw;
    return out;
#endif
}

__device__ __forceinline__ float2 oktin_bf162_to_f32x2(__nv_bfloat162 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(v);
#else
    return make_float2(oktin_bf16_to_f32(v.x), oktin_bf16_to_f32(v.y));
#endif
}

// Portable signed INT8x4 dot-product helper: hardware __dp4a on Pascal+ (sm_61+),
// exact software fallback on Maxwell (sm_50/sm_52) and Pascal GP100 (sm_60).
static __device__ __forceinline__ int oktin_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    uint32_t ua = (uint32_t)a;
    uint32_t ub = (uint32_t)b;
    int p0 = (int)(int8_t)ua * (int)(int8_t)ub;
    int p1 = (int)(int8_t)(ua >> 8) * (int)(int8_t)(ub >> 8);
    int p2 = (int)(int8_t)(ua >> 16) * (int)(int8_t)(ub >> 16);
    int p3 = (int)(int8_t)(ua >> 24) * (int)(int8_t)(ub >> 24);
    return (int)((uint32_t)c + (uint32_t)p0 + (uint32_t)p1 + (uint32_t)p2 + (uint32_t)p3);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void oktin_cp_async_u128(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void oktin_cp_async_u64(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void oktin_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void oktin_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

extern "C" {

int oktin_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count;
}

int oktin_cuda_malloc(void** dev_ptr, size_t bytes) {
    return (int)cudaMalloc(dev_ptr, bytes);
}

int oktin_cuda_free(void* dev_ptr) {
    return (int)cudaFree(dev_ptr);
}

int oktin_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

int oktin_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int oktin_cuda_enable_blocking_sync() {
    cudaError_t err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (err == cudaErrorSetOnActiveProcess) {
        cudaGetLastError();
        return 0;
    }
    return (int)err;
}

int oktin_cuda_synchronize() {
    return (int)cudaDeviceSynchronize();
}

int oktin_cuda_reset_device() {
    return (int)cudaDeviceReset();
}

// Thread-local active stream for CUDA Graph capture and concurrent engine safety
#if defined(_MSC_VER)
static __declspec(thread) cudaStream_t g_decode_stream = 0;
#else
static thread_local cudaStream_t g_decode_stream = 0;
#endif

static inline cudaStream_t decode_stream() {
    return g_decode_stream;
}

void* oktin_cuda_get_active_stream(void) {
    return (void*)g_decode_stream;
}

void oktin_cuda_set_active_stream(void* stream) {
    g_decode_stream = (cudaStream_t)stream;
}

int oktin_cuda_stream_create(void** out_stream) {
    cudaStream_t s = 0;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return (int)err;
    g_decode_stream = s;
    *out_stream = (void*)s;
    return 0;
}

int oktin_cuda_stream_create_detached(void** out_stream) {
    cudaStream_t s = 0;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return (int)err;
    *out_stream = (void*)s;
    return 0;
}

int oktin_cuda_stream_destroy(void* stream) {
    if (g_decode_stream == (cudaStream_t)stream) g_decode_stream = 0;
    return stream ? (int)cudaStreamDestroy((cudaStream_t)stream) : 0;
}

int oktin_cuda_stream_sync(void* stream) {
    return (int)cudaStreamSynchronize((cudaStream_t)stream);
}

int oktin_cuda_copy_kv(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
}

int oktin_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream);
}

int oktin_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
}

int oktin_cuda_graph_begin_capture(void* stream) {
    return (int)cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeThreadLocal);
}

int oktin_cuda_graph_abort_capture(void* stream) {
    if (!stream) return 0;
    cudaGraph_t graph = 0;
    cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (graph) {
        cudaGraphDestroy(graph);
    }
    cudaGetLastError();
    return 0;
}

int oktin_cuda_graph_end_and_instantiate(void* stream, void** out_graph, void** out_exec) {
    cudaGraph_t graph = 0;
    cudaGraphExec_t exec = 0;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (err != cudaSuccess) return (int)err;
    err = cudaGraphInstantiate(&exec, graph, 0, 0, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(graph);
        return (int)err;
    }
    *out_graph = (void*)graph;
    *out_exec = (void*)exec;
    return 0;
}

int oktin_cuda_graph_launch(void* exec, void* stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream);
}

int oktin_cuda_graph_destroy(void* graph, void* exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec);
    if (graph) cudaGraphDestroy((cudaGraph_t)graph);
    return 0;
}

// 1. bf16_rmsnorm: RMSNorm with FP32 accumulation
__global__ void kernel_bf16_rmsnorm(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out,
    int hidden,
    float eps
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    const float* row_x = x + (size_t)row * hidden;
    float* row_out = out + (size_t)row * hidden;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = row_x[i];
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;
    if (lane == 0) {
        sdata[warp_id] = sum_sq;
    }
    __syncthreads();
    if (warp_id == 0) {
        float wsum = (lane < num_warps) ? sdata[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_down_sync(0xffffffff, wsum, off);
        }
        if (lane == 0) {
            sdata[0] = rsqrtf((wsum / (float)hidden) + eps);
        }
    }
    __syncthreads();
    float inv_rms = sdata[0];
    for (int i = tid; i < hidden; i += blockDim.x) {
        float w = oktin_bf16_to_f32(weight[i]);
        row_out[i] = row_x[i] * inv_rms * w;
    }
}

int oktin_bf16_rmsnorm(
    const float* d_x,
    const void* d_weight_bf16,
    float* d_out,
    int rows,
    int hidden,
    float eps
) {
    int threads = 256;
    while (threads > hidden && threads > 32) threads >>= 1;
    kernel_bf16_rmsnorm<<<rows, threads, threads * sizeof(float), decode_stream()>>>(
        d_x,
        (const __nv_bfloat16*)d_weight_bf16,
        d_out,
        hidden,
        eps
    );
    return (int)cudaGetLastError();
}

// 2. bf16_gemv_matmul: BM=4 register-tiled warp-per-row BF16 GEMM (reads each weight once for 4 tokens)
__global__ void kernel_bf16_gemv_matmul(
    const __nv_bfloat16* __restrict__ weight, // [out_dim, in_dim]
    const float* __restrict__ x,              // [batch, in_dim]
    float* __restrict__ out,                  // [batch, out_dim]
    int batch,
    int out_dim,
    int in_dim
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_in_block;
    if (row >= out_dim) return;

    int b0 = blockIdx.y * 4;
    int bm = batch - b0;
    if (bm > 4) bm = 4;

    const __nv_bfloat16* w_row = weight + (size_t)row * in_dim;
    const float* x0 = x + (size_t)b0 * in_dim;
    const float* x1 = (bm > 1) ? x0 + in_dim : x0;
    const float* x2 = (bm > 2) ? x1 + in_dim : x0;
    const float* x3 = (bm > 3) ? x2 + in_dim : x0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    bool aligned16 = (((uintptr_t)w_row & 15) == 0) && ((in_dim & 7) == 0)
        && (((uintptr_t)x0 & 15) == 0)
        && (bm < 2 || ((uintptr_t)x1 & 15) == 0)
        && (bm < 3 || ((uintptr_t)x2 & 15) == 0)
        && (bm < 4 || ((uintptr_t)x3 & 15) == 0);

    if (aligned16 && bm == 4) {
        int vec8 = in_dim >> 3;
        const uint4* w_u4 = (const uint4*)w_row;
        const float4* x0_f4 = (const float4*)x0;
        const float4* x1_f4 = (const float4*)x1;
        const float4* x2_f4 = (const float4*)x2;
        const float4* x3_f4 = (const float4*)x3;
        for (int col = lane; col < vec8; col += 32) {
            uint4 w8 = w_u4[col];
            float2 w01 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.x));
            float2 w23 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.y));
            float2 w45 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.z));
            float2 w67 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.w));
            int xc = col << 1;

            float4 a = x0_f4[xc];
            float4 b = x0_f4[xc + 1];
            s0 = fmaf(w01.x, a.x, s0); s0 = fmaf(w01.y, a.y, s0);
            s0 = fmaf(w23.x, a.z, s0); s0 = fmaf(w23.y, a.w, s0);
            s0 = fmaf(w45.x, b.x, s0); s0 = fmaf(w45.y, b.y, s0);
            s0 = fmaf(w67.x, b.z, s0); s0 = fmaf(w67.y, b.w, s0);

            a = x1_f4[xc]; b = x1_f4[xc + 1];
            s1 = fmaf(w01.x, a.x, s1); s1 = fmaf(w01.y, a.y, s1);
            s1 = fmaf(w23.x, a.z, s1); s1 = fmaf(w23.y, a.w, s1);
            s1 = fmaf(w45.x, b.x, s1); s1 = fmaf(w45.y, b.y, s1);
            s1 = fmaf(w67.x, b.z, s1); s1 = fmaf(w67.y, b.w, s1);

            a = x2_f4[xc]; b = x2_f4[xc + 1];
            s2 = fmaf(w01.x, a.x, s2); s2 = fmaf(w01.y, a.y, s2);
            s2 = fmaf(w23.x, a.z, s2); s2 = fmaf(w23.y, a.w, s2);
            s2 = fmaf(w45.x, b.x, s2); s2 = fmaf(w45.y, b.y, s2);
            s2 = fmaf(w67.x, b.z, s2); s2 = fmaf(w67.y, b.w, s2);

            a = x3_f4[xc]; b = x3_f4[xc + 1];
            s3 = fmaf(w01.x, a.x, s3); s3 = fmaf(w01.y, a.y, s3);
            s3 = fmaf(w23.x, a.z, s3); s3 = fmaf(w23.y, a.w, s3);
            s3 = fmaf(w45.x, b.x, s3); s3 = fmaf(w45.y, b.y, s3);
            s3 = fmaf(w67.x, b.z, s3); s3 = fmaf(w67.y, b.w, s3);
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            float wf = oktin_bf16_to_f32(w_row[col]);
            s0 = fmaf(wf, x0[col], s0);
            if (bm > 1) s1 = fmaf(wf, x1[col], s1);
            if (bm > 2) s2 = fmaf(wf, x2[col], s2);
            if (bm > 3) s3 = fmaf(wf, x3[col], s3);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(0xffffffff, s0, offset);
        if (bm > 1) s1 += __shfl_down_sync(0xffffffff, s1, offset);
        if (bm > 2) s2 += __shfl_down_sync(0xffffffff, s2, offset);
        if (bm > 3) s3 += __shfl_down_sync(0xffffffff, s3, offset);
    }
    if (lane == 0) {
        out[(size_t)b0 * out_dim + row] = s0;
        if (bm > 1) out[(size_t)(b0 + 1) * out_dim + row] = s1;
        if (bm > 2) out[(size_t)(b0 + 2) * out_dim + row] = s2;
        if (bm > 3) out[(size_t)(b0 + 3) * out_dim + row] = s3;
    }
}

int oktin_bf16_gemv_matmul(
    const void* d_weight_bf16,
    const float* d_x,
    float* d_out,
    int batch,
    int out_dim,
    int in_dim
) {
    if (batch <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    dim3 grid((out_dim + 3) / 4, (batch + 3) / 4);
    int threads = 128; // 4 warps/block
    kernel_bf16_gemv_matmul<<<grid, threads, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_weight_bf16,
        d_x,
        d_out,
        batch,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// 3. rope_apply: in-place RoPE half-rotation
__global__ void kernel_rope_apply(
    float* __restrict__ vec, // [num_heads, head_dim]
    int num_heads,
    int head_dim,
    int pos,
    float theta
) {
    int h = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim / 2;
    if (h >= num_heads || idx >= half) return;

    float* head_ptr = vec + (size_t)h * head_dim;
    float freq = 1.0f / powf(theta, (2.0f * (float)idx) / (float)head_dim);
    float angle = (float)pos * freq;
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    float x0 = head_ptr[idx];
    float x1 = head_ptr[idx + half];
    head_ptr[idx] = x0 * cos_a - x1 * sin_a;
    head_ptr[idx + half] = x1 * cos_a + x0 * sin_a;
}

int oktin_rope_apply(
    float* d_vec,
    int num_heads,
    int head_dim,
    int pos,
    float theta
) {
    int half = head_dim / 2;
    if (half <= 0) return 0;
    kernel_rope_apply<<<num_heads, half, 0, decode_stream()>>>(d_vec, num_heads, head_dim, pos, theta);
    return (int)cudaGetLastError();
}

// 4. swiglu_silu_mul: silu(gate) * up
__global__ void kernel_swiglu_silu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n >> 2;
    if (tid < n4 && ((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)out) & 15) == 0)) {
        float4 g4 = ((const float4*)gate)[tid];
        float4 u4 = ((const float4*)up)[tid];
        float4 o4;
        o4.x = (g4.x / (1.0f + __expf(-g4.x))) * u4.x;
        o4.y = (g4.y / (1.0f + __expf(-g4.y))) * u4.y;
        o4.z = (g4.z / (1.0f + __expf(-g4.z))) * u4.z;
        o4.w = (g4.w / (1.0f + __expf(-g4.w))) * u4.w;
        ((float4*)out)[tid] = o4;
        return;
    }
    int base = tid << 2;
    for (int k = 0; k < 4; ++k) {
        int i = base + k;
        if (i < n) {
            float g = gate[i];
            out[i] = (g / (1.0f + __expf(-g))) * up[i];
        }
    }
}

int oktin_swiglu_silu_mul(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_swiglu_silu_mul<<<blocks, threads, 0, decode_stream()>>>(d_gate, d_up, d_out, n);
    return (int)cudaGetLastError();
}

// 5. gqa_attention_kv: Grouped-Query Attention with persistent VRAM KV cache
__global__ void kernel_gqa_attention_kv(
    const float* __restrict__ q,       // [num_heads, head_dim]
    const float* __restrict__ k_cache, // [seq_len, num_kv_heads * head_dim]
    const float* __restrict__ v_cache, // [seq_len, num_kv_heads * head_dim]
    float* __restrict__ out,           // [num_heads, head_dim]
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8; // supports head_dim up to 256 (32 * 8)

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    // 8 warps split seq_len with ZERO __syncthreads() inside the loop
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const float* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const float* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], __ldg(&k_head[lane + i * 32]), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, __ldg(&v_head[lane + i * 32]), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    // Merge 8 warp states once at the end (only 2 barriers total)
    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

// 5b. gqa_attention_kv_bf16: 8-warp online-softmax GQA reading BF16 KV cache (2x less VRAM & 2x bandwidth!)
__global__ void kernel_gqa_attention_kv_bf16(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    kernel_gqa_attention_kv_bf16<<<num_heads, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_len,
        scale
    );
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv(
    const float* d_q,
    const float* d_k_cache,
    const float* d_v_cache,
    float* d_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    int threads = 1;
    while (threads < head_dim) threads <<= 1;
    if (threads > 256) threads = 256;
    kernel_gqa_attention_kv<<<num_heads, 256, 0, decode_stream()>>>(
        d_q, d_k_cache, d_v_cache, d_out, num_heads, num_kv_heads, head_dim, seq_len, scale
    );
    return (int)cudaGetLastError();
}

// 6. argmax_sample: single-block parallel argmax returning uint32_t token ID
__global__ void kernel_argmax_sample(
    const float* __restrict__ logits,
    int n,
    uint32_t* __restrict__ out_idx
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    int tid = threadIdx.x;
    float best_v = -1e38f;
    uint32_t best_i = 0;

    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out_idx = s_idx[0];
    }
}

int oktin_argmax_sample(
    const float* d_logits,
    int n,
    uint32_t* d_out_idx
) {
    kernel_argmax_sample<<<1, 256, 0, decode_stream()>>>(d_logits, n, d_out_idx);
    return (int)cudaGetLastError();
}

// 6b. apply_repetition_penalty: penalize logits for recently emitted token IDs (anti-loop for Q4)
__global__ void kernel_apply_repetition_penalty(
    float* __restrict__ logits,
    int vocab_size,
    const uint32_t* __restrict__ recent_tokens,
    int n_recent,
    float penalty
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_recent) {
        uint32_t tid = recent_tokens[i];
        if (tid < (uint32_t)vocab_size) {
            for (int j = 0; j < i; ++j) {
                if (recent_tokens[j] == tid) return;
            }
            float v = logits[tid];
            logits[tid] = (v > 0.0f) ? (v / penalty) : (v * penalty);
        }
    }
}

int oktin_apply_repetition_penalty(
    float* d_logits,
    int vocab_size,
    const uint32_t* d_recent_tokens,
    int n_recent,
    float penalty
) {
    if (n_recent <= 0 || penalty <= 1.0f) return 0;
    int threads = 128;
    int blocks = (n_recent + threads - 1) / threads;
    kernel_apply_repetition_penalty<<<blocks, threads, 0, decode_stream()>>>(
        d_logits, vocab_size, d_recent_tokens, n_recent, penalty
    );
    return (int)cudaGetLastError();
}

// 7. embed_lookup_bf16: copy one BF16 embedding row into FP32 output buffer
__global__ void kernel_embed_lookup_bf16(
    const __nv_bfloat16* __restrict__ table,
    int token_id,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        out[i] = oktin_bf16_to_f32(table[(size_t)token_id * hidden + i]);
    }
}

int oktin_embed_lookup_bf16(
    const void* d_table_bf16,
    int token_id,
    int hidden,
    float* d_out
) {
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_bf16<<<blocks, threads, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_table_bf16,
        token_id,
        hidden,
        d_out
    );
    return (int)cudaGetLastError();
}

// 8. add_bias_f32: dst[i] += src[i] (supports BF16 bias or FP32 bias)
__global__ void kernel_add_bf16_bias(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ bias,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += oktin_bf16_to_f32(bias[i]);
    }
}

int oktin_add_bf16_bias(float* d_dst, const void* d_bias_bf16, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_add_bf16_bias<<<blocks, threads, 0, decode_stream()>>>(d_dst, (const __nv_bfloat16*)d_bias_bf16, n);
    return (int)cudaGetLastError();
}

// 9. add_inplace_f32: a[i] += b[i]
__global__ void kernel_add_inplace_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

int oktin_add_inplace_f32(float* d_a, const float* d_b, int n) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_add_inplace_f32<<<blocks, threads, 0, decode_stream()>>>(d_a, d_b, n);
    return (int)cudaGetLastError();
}

// 10b. kv_append_bf16: convert FP32 k/v into BF16 cache[pos * kv_dim .. (pos+1) * kv_dim]
__global__ void kernel_kv_append_bf16(
    __nv_bfloat16* __restrict__ cache,
    const float* __restrict__ src,
    int pos,
    int kv_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        cache[(size_t)pos * kv_dim + i] = oktin_f32_to_bf16(src[i]);
    }
}

int oktin_kv_append_bf16(void* d_cache_bf16, const float* d_src, int pos, int kv_dim) {
    int threads = 256;
    int blocks = (kv_dim + threads - 1) / threads;
    kernel_kv_append_bf16<<<blocks, threads, 0, decode_stream()>>>((__nv_bfloat16*)d_cache_bf16, d_src, pos, kv_dim);
    return (int)cudaGetLastError();
}

// 11. bf16_gemv_fast: warp-per-row BF16 GEMV using 128-bit uint4 (8x BF16) LDG.128 loads
__global__ void kernel_bf16_gemv_fast(
    const __nv_bfloat16* __restrict__ weight, // [out_dim, in_dim]
    const float* __restrict__ x,              // [in_dim]
    float* __restrict__ out,                  // [out_dim]
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    const __nv_bfloat16* w_row = weight + (size_t)warp_global * in_dim;
    float sum = 0.0f;

    if ((((uintptr_t)w_row & 15) == 0) && (((uintptr_t)x & 15) == 0) && ((in_dim & 7) == 0)) {
        int vec8 = in_dim >> 3;
        const uint4* w_u4 = (const uint4*)w_row;
        const float4* x_f4 = (const float4*)x;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        for (int col = lane; col < vec8; col += 32) {
            uint4 w8 = w_u4[col];
            float4 x0 = x_f4[col << 1];
            float4 x1 = x_f4[(col << 1) + 1];
            float2 w01 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.x));
            float2 w23 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.y));
            float2 w45 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.z));
            float2 w67 = oktin_bf162_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&w8.w));
            sum0 = fmaf(w01.x, x0.x, sum0);
            sum1 = fmaf(w01.y, x0.y, sum1);
            sum0 = fmaf(w23.x, x0.z, sum0);
            sum1 = fmaf(w23.y, x0.w, sum1);
            sum0 = fmaf(w45.x, x1.x, sum0);
            sum1 = fmaf(w45.y, x1.y, sum1);
            sum0 = fmaf(w67.x, x1.z, sum0);
            sum1 = fmaf(w67.y, x1.w, sum1);
        }
        sum = sum0 + sum1;
    } else if ((((uintptr_t)w_row & 3) == 0) && (((uintptr_t)x & 7) == 0)) {
        int vec_dim = in_dim >> 1;
        const __nv_bfloat162* w2 = (const __nv_bfloat162*)w_row;
        const float2* x2 = (const float2*)x;
        for (int col = lane; col < vec_dim; col += 32) {
            float2 wf = oktin_bf162_to_f32x2(w2[col]);
            float2 xf = x2[col];
            sum = fmaf(wf.x, xf.x, sum);
            sum = fmaf(wf.y, xf.y, sum);
        }
        if ((in_dim & 1) && lane == 0) {
            sum = fmaf(oktin_bf16_to_f32(w_row[in_dim - 1]), x[in_dim - 1], sum);
        }
    } else {
        for (int col = lane; col < in_dim; col += 32) {
            sum = fmaf(oktin_bf16_to_f32(w_row[col]), x[col], sum);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[warp_global] = sum;
    }
}

int oktin_bf16_gemv_fast(
    const void* d_weight_bf16,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim
) {
    int warps_per_block = 4; // 128 threads/block
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    kernel_bf16_gemv_fast<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_weight_bf16,
        d_x,
        d_out,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// 12. q4_gemv_fast: in-situ symmetric group-wise 4-bit GEMV (group_size = 64)
// Packing: 2 weights per byte, lo = (q0 + 8), hi = (q1 + 8) << 4
// Scale: 1 BF16 scale per 64 weights (0.53125 bytes/weight â€” tighter than GGUF Q4_K_M!)
static inline bool oktin_q4_use_u128(int in_dim) {
    // 16B uint4 = 32 Q4 weights; 256-elem alignment guarantees an even number of uint4 loads
    // (complete 2-lane Q4_G64 groups), unlocking 128-bit coalesced loads on 1536/2560/3584 dims.
    return (in_dim & 255) == 0 && in_dim >= 256;
}

// Per-device cached hardware __dp4a capability (sm_61+).
// Requires OKTIN_HAS_SM61_CODE from build.rs AND attr.binaryVersion >= 61 so neither
// single-arch sm_50 builds (JIT'd on sm_61+) nor gap fatbins (e.g. sm_60,sm_75 run on sm_61)
// ever dispatch compiled-out u128/lmhead_smem/qkv<true>/swiglu<true> stubs.
#ifdef OKTIN_HAS_SM61_CODE
__global__ void kernel_q4_gemv_dp4a_u128(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int out_dim,
    int in_dim
);
static std::atomic<int8_t> g_dev_has_dp4a[64]; // 0 = unknown, 1 = < sm_61, 2 = >= sm_61
static inline bool oktin_device_has_dp4a() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    int8_t cached = g_dev_has_dp4a[dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached == 2;
    int major = 0, minor = 0;
    cudaFuncAttributes attr;
    bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
        && cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess
        && (major * 10 + minor) >= 61
        && cudaFuncGetAttributes(&attr, kernel_q4_gemv_dp4a_u128) == cudaSuccess
        && attr.binaryVersion >= 61;
    g_dev_has_dp4a[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}
#else
static inline bool oktin_device_has_dp4a() {
    return false;
}
#endif

__device__ __forceinline__ float oktin_fp32_q4_u32_dot(uint32_t p, const float4* x4, int col4_base) {
    float4 a = __ldg(&x4[col4_base]);
    float4 b = __ldg(&x4[col4_base + 1]);
    float gs = 0.0f;
    gs = fmaf((float)((int)( p        & 0x0F) - 8), a.x, gs);
    gs = fmaf((float)((int)((p >>  4) & 0x0F) - 8), a.y, gs);
    gs = fmaf((float)((int)((p >>  8) & 0x0F) - 8), a.z, gs);
    gs = fmaf((float)((int)((p >> 12) & 0x0F) - 8), a.w, gs);
    gs = fmaf((float)((int)((p >> 16) & 0x0F) - 8), b.x, gs);
    gs = fmaf((float)((int)((p >> 20) & 0x0F) - 8), b.y, gs);
    gs = fmaf((float)((int)((p >> 24) & 0x0F) - 8), b.z, gs);
    gs = fmaf((float)((int)((p >> 28) & 0x0F) - 8), b.w, gs);
    return gs;
}

__global__ void kernel_q4_gemv_fast(
    const uint8_t* __restrict__ weight_q4,   // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const float* __restrict__ x,             // [in_dim]
    float* __restrict__ out,                 // [out_dim]
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    int packed_u32 = in_dim >> 3;          // in_dim / 8 (4 packed bytes = 8 weights)
    int groups_per_row = in_dim >> 6;      // in_dim / 64
    const uint32_t* w_u32 = (const uint32_t*)(weight_q4 + (size_t)warp_global * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)warp_global * groups_per_row;
    const float4* x4 = (const float4*)x;

    float sum = 0.0f;
    for (int col4 = lane; col4 < packed_u32; col4 += 32) {
        uint32_t p = __ldg(&w_u32[col4]);
        float s = oktin_bf16_to_f32(__ldg(&s_row[col4 >> 3]));
        sum = fmaf(oktin_fp32_q4_u32_dot(p, x4, col4 * 2), s, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[warp_global] = sum;
    }
}

__global__ void kernel_q4_gemv_fast_u128(
    const uint8_t* __restrict__ weight_q4,   // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const float* __restrict__ x,             // [in_dim]
    float* __restrict__ out,                 // [out_dim]
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    int packed_u128 = in_dim >> 5;         // 16 bytes = 32 weights per uint4
    int groups_per_row = in_dim >> 6;      // in_dim / 64
    const uint4* w_u128 = (const uint4*)(weight_q4 + (size_t)warp_global * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)warp_global * groups_per_row;
    const float4* x4 = (const float4*)x;

    float sum = 0.0f;
    for (int col16 = lane; col16 < packed_u128; col16 += 32) {
        uint4 p = __ldg(&w_u128[col16]);
        float s = oktin_bf16_to_f32(__ldg(&s_row[col16 >> 1]));
        int base = col16 * 8;
        float gs = oktin_fp32_q4_u32_dot(p.x, x4, base)
                 + oktin_fp32_q4_u32_dot(p.y, x4, base + 2)
                 + oktin_fp32_q4_u32_dot(p.z, x4, base + 4)
                 + oktin_fp32_q4_u32_dot(p.w, x4, base + 6);
        sum = fmaf(gs, s, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[warp_global] = sum;
    }
}

int oktin_q4_gemv_fast(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const float* d_x,
    float* d_out,
    int out_dim,
    int in_dim
) {
    if (out_dim <= 0 || in_dim == 0) return 0;
    if (in_dim < 0 || (in_dim & 63) != 0) return (int)cudaErrorInvalidValue;
    // Hard preconditions: float4 loads require 16B-aligned d_x; uint32_t fallback requires 4B weights.
    if ((((uintptr_t)d_x) & 15u) != 0u || (((uintptr_t)d_weight_q4) & 3u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    int warps_per_block = 4; // 128 threads/block
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    bool w_aligned16 = (((uintptr_t)d_weight_q4) & 15u) == 0u;
    if (w_aligned16 && oktin_q4_use_u128(in_dim)) {
        kernel_q4_gemv_fast_u128<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            d_x,
            d_out,
            out_dim,
            in_dim
        );
    } else {
        kernel_q4_gemv_fast<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            d_x,
            d_out,
            out_dim,
            in_dim
        );
    }
    return (int)cudaGetLastError();
}

// 12b. q4_gemm_prefill: batched M>1 Q4_G64 x Q8_G64 DP4A GEMM (zero FP32 weight dequant,
// reads each weight uint2 ONCE across 8 prompt tokens simultaneously!)
__global__ void kernel_quantize_q8_g64_batch(
    const float* __restrict__ x,          // [batch_m, n]
    int2* __restrict__ out_pairs,         // [batch_m, n / 8]
    float* __restrict__ out_scales,       // [batch_m, n / 64]
    float* __restrict__ out_bias,         // [batch_m, n / 64]
    int batch_m,
    int n_groups
) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    if (g >= n_groups || m >= batch_m) return;
    int t = threadIdx.x; // 0..63
    int lane = t & 31;
    int wid = t >> 5;
    int n = n_groups * 64;

    float v = x[(size_t)m * n + (size_t)g * 64 + t];
    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
    }
    __shared__ float s_max[2];
    __shared__ int s_sum[2];
    __shared__ int8_t s_q[64];

    if (lane == 0) s_max[wid] = a;
    __syncthreads();

    float max_abs = fmaxf(s_max[0], s_max[1]);
    float scale = max_abs * (1.0f / 127.0f);
    float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    s_q[t] = (int8_t)q;

    int qsum = q;
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffff, qsum, off);
    }
    if (lane == 0) s_sum[wid] = qsum;
    __syncthreads();

    size_t g_idx = (size_t)m * n_groups + (size_t)g;
    if (t == 0) {
        out_scales[g_idx] = scale;
        out_bias[g_idx] = -8.0f * (float)(s_sum[0] + s_sum[1]) * scale;
    }
    if (t < 8) {
        int b = t * 8;
        uint32_t xe = ((uint32_t)(uint8_t)s_q[b + 0])
                    | ((uint32_t)(uint8_t)s_q[b + 2] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 4] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 6] << 24);
        uint32_t xo = ((uint32_t)(uint8_t)s_q[b + 1])
                    | ((uint32_t)(uint8_t)s_q[b + 3] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 5] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 7] << 24);
        out_pairs[g_idx * 8 + t] = make_int2((int)xe, (int)xo);
    }
}

// Fused SwiGLU + Q8_G64 batch quantization: computes silu(gate)*up in registers
// and writes packed int2 pairs + scale + bias directly, skipping global VRAM round-trip.
__global__ void kernel_swiglu_silu_mul_quantize_q8_g64_batch(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int batch_m,
    int n_groups
) {
    int g = blockIdx.x;
    int m = blockIdx.y;
    int t = threadIdx.x; // 0..63
    if (m >= batch_m || g >= n_groups) return;

    int n = n_groups << 6;
    size_t idx = (size_t)m * n + (size_t)(g << 6) + t;
    float gv = gate[idx];
    float v = (gv / (1.0f + __expf(-gv))) * up[idx];
    float a = fabsf(v);

    int wid = t >> 5;
    int lane = t & 31;
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
    }

    __shared__ float s_max[2];
    __shared__ int s_sum[2];
    __shared__ int8_t s_q[64];

    if (lane == 0) s_max[wid] = a;
    __syncthreads();

    float max_abs = fmaxf(s_max[0], s_max[1]);
    float scale = max_abs * (1.0f / 127.0f);
    float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    s_q[t] = (int8_t)q;

    int qsum = q;
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffff, qsum, off);
    }
    if (lane == 0) s_sum[wid] = qsum;
    __syncthreads();

    size_t g_idx = (size_t)m * n_groups + (size_t)g;
    if (t == 0) {
        out_scales[g_idx] = scale;
        out_bias[g_idx] = -8.0f * (float)(s_sum[0] + s_sum[1]) * scale;
    }
    if (t < 8) {
        int b = t * 8;
        uint32_t xe = ((uint32_t)(uint8_t)s_q[b + 0])
                    | ((uint32_t)(uint8_t)s_q[b + 2] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 4] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 6] << 24);
        uint32_t xo = ((uint32_t)(uint8_t)s_q[b + 1])
                    | ((uint32_t)(uint8_t)s_q[b + 3] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 5] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 7] << 24);
        out_pairs[g_idx * 8 + t] = make_int2((int)xe, (int)xo);
    }
}

int oktin_swiglu_silu_mul_quantize_q8_g64_batch(
    const float* d_gate,
    const float* d_up,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int batch_m,
    int n
) {
    if (batch_m <= 0 || n <= 0) return 0;
    if (!d_gate || !d_up || !d_out_pairs || !d_out_scales || !d_out_bias) {
        return (int)cudaErrorInvalidValue;
    }
    if ((n & 63) != 0) return (int)cudaErrorInvalidValue;
    int n_groups = n >> 6;
    dim3 grid(n_groups, batch_m);
    kernel_swiglu_silu_mul_quantize_q8_g64_batch<<<grid, 64, 0, decode_stream()>>>(
        d_gate, d_up, (int2*)d_out_pairs, d_out_scales, d_out_bias, batch_m, n_groups
    );
    return (int)cudaGetLastError();
}

int oktin_quantize_q8_g64_batch(
    const float* d_x,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int batch_m,
    int n
) {
    int n_groups = n >> 6;
    if (n_groups <= 0 || batch_m <= 0) return 0;
    dim3 grid(n_groups, batch_m);
    kernel_quantize_q8_g64_batch<<<grid, 64, 0, decode_stream()>>>(
        d_x, (int2*)d_out_pairs, d_out_scales, d_out_bias, batch_m, n_groups
    );
    return (int)cudaGetLastError();
}

// Fast 2D-tiled DP4A prefill GEMM: grid = (ceil(out_dim/4), ceil(batch_m/8))
// Each warp loads 1 weight row ONCE per tile of 8 tokens and computes all 8 dots via __dp4a.
__global__ void kernel_q4_gemm_dp4a_prefill(
    const uint8_t* __restrict__ weight_q4,    // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const int2* __restrict__ x_pairs,         // [batch_m, in_dim / 8]
    const float* __restrict__ x_scales,       // [batch_m, in_dim / 64]
    const float* __restrict__ x_bias,         // [batch_m, in_dim / 64]
    float* __restrict__ out,                  // [batch_m, out_dim]
    int batch_m,
    int out_dim,
    int in_dim
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int m0 = blockIdx.y * 8;
    if (row >= out_dim || m0 >= batch_m) return;
    int m_cnt = (batch_m - m0 < 8) ? (batch_m - m0) : 8;

    int packed_u64 = in_dim >> 4; // 8 bytes = 16 Q4 weights per uint2
    int groups_per_row = in_dim >> 6;
    const uint2* w_u64 = (const uint2*)(weight_q4 + (size_t)row * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)row * groups_per_row;
    const int4* x_i4 = (const int4*)x_pairs;
    int i4_stride = packed_u64;
    bool is_group_leader = ((lane & 3) == 0);

    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        uint2 pw = __ldg(&w_u64[col8]);
        int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
        int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
        int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
        int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
        float sw = oktin_bf16_to_f32(__ldg(&s_row[g]));

        for (int t = 0; t < m_cnt; ++t) {
            int4 xv = __ldg(&x_i4[(size_t)(m0 + t) * i4_stride + col8]);
            int dot = oktin_dp4a(w_lo0, xv.x, 0);
            dot = oktin_dp4a(w_hi0, xv.y, dot);
            dot = oktin_dp4a(w_lo1, xv.z, dot);
            dot = oktin_dp4a(w_hi1, xv.w, dot);
            size_t xg = (size_t)(m0 + t) * groups_per_row + g;
            float xs = __ldg(&x_scales[xg]);
            float xb = is_group_leader ? __ldg(&x_bias[xg]) : 0.0f;
            sums[t] = fmaf((float)dot * xs + xb, sw, sums[t]);
        }
    }

    for (int t = 0; t < m_cnt; ++t) {
        float v = sums[t];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) {
            out[(size_t)(m0 + t) * out_dim + row] = v;
        }
    }
}

// Double-buffered cp.async DP4A prefill GEMM (Ampere+ sm_80+; clean fallback on < sm_80).
// Overlaps global->shared weight loads with INT4xINT8 __dp4a math across TM in {8, 16} tokens.
} // extern "C"

template <int TM>
__device__ __forceinline__ void q4_gemm_dp4a_prefill_async_body(
    const uint8_t* __restrict__ weight_q4,    // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const int2* __restrict__ x_pairs,         // [batch_m, in_dim / 8]
    const float* __restrict__ x_scales,       // [batch_m, in_dim / 64]
    const float* __restrict__ x_bias,         // [batch_m, in_dim / 64]
    float* __restrict__ out,                  // [batch_m, out_dim]
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_in_block;
    int m0 = blockIdx.y * TM;
    if (row >= out_dim || m0 >= batch_m) return;
    int m_cnt = (batch_m - m0 < TM) ? (batch_m - m0) : TM;

    int packed_u64 = in_dim >> 4; // 8 bytes = 16 Q4 weights per uint2
    int groups_per_row = in_dim >> 6;
    const uint2* w_u64 = (const uint2*)(weight_q4 + (size_t)row * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)row * groups_per_row;
    const int4* x_i4 = (const int4*)x_pairs;
    int i4_stride = packed_u64;
    bool is_group_leader = ((lane & 3) == 0);

    float sums[TM];
    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        sums[t] = 0.0f;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint2 s_w[2][4][32];
    int n_steps = (packed_u64 + 31) >> 5;
    int stage = 0;

    // Prologue: issue 8-byte async load for step 0
    if (n_steps > 0) {
        int col8 = lane;
        if (col8 < packed_u64) {
            oktin_cp_async_u64(&s_w[0][warp_in_block][lane], &w_u64[col8]);
        }
        oktin_cp_async_commit();
    }

    for (int step = 0; step < n_steps; ++step) {
        int next_stage = stage ^ 1;
        int next_col8 = (step + 1) * 32 + lane;
        bool has_next = (step + 1 < n_steps);
        if (has_next && next_col8 < packed_u64) {
            oktin_cp_async_u64(&s_w[next_stage][warp_in_block][lane], &w_u64[next_col8]);
        }
        oktin_cp_async_commit();
        oktin_cp_async_wait_group<1>();

        int col8 = step * 32 + lane;
        if (col8 < packed_u64) {
            int g = col8 >> 2;
            uint2 pw = s_w[stage][warp_in_block][lane];
            int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
            int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
            int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
            int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
            float sw = oktin_bf16_to_f32(__ldg(&s_row[g]));

            #pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t < m_cnt) {
                    int4 xv = __ldg(&x_i4[(size_t)(m0 + t) * i4_stride + col8]);
                    int dot = oktin_dp4a(w_lo0, xv.x, 0);
                    dot = oktin_dp4a(w_hi0, xv.y, dot);
                    dot = oktin_dp4a(w_lo1, xv.z, dot);
                    dot = oktin_dp4a(w_hi1, xv.w, dot);
                    size_t xg = (size_t)(m0 + t) * groups_per_row + g;
                    float xs = __ldg(&x_scales[xg]);
                    float xb = is_group_leader ? __ldg(&x_bias[xg]) : 0.0f;
                    sums[t] = fmaf((float)dot * xs + xb, sw, sums[t]);
                }
            }
        }
        stage = next_stage;
    }
    oktin_cp_async_wait_group<0>();
#else
    for (int col8 = lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        uint2 pw = __ldg(&w_u64[col8]);
        int w_lo0 = (int)(pw.x & 0x0F0F0F0Fu);
        int w_hi0 = (int)((pw.x >> 4) & 0x0F0F0F0Fu);
        int w_lo1 = (int)(pw.y & 0x0F0F0F0Fu);
        int w_hi1 = (int)((pw.y >> 4) & 0x0F0F0F0Fu);
        float sw = oktin_bf16_to_f32(__ldg(&s_row[g]));

        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < m_cnt) {
                int4 xv = __ldg(&x_i4[(size_t)(m0 + t) * i4_stride + col8]);
                int dot = oktin_dp4a(w_lo0, xv.x, 0);
                dot = oktin_dp4a(w_hi0, xv.y, dot);
                dot = oktin_dp4a(w_lo1, xv.z, dot);
                dot = oktin_dp4a(w_hi1, xv.w, dot);
                size_t xg = (size_t)(m0 + t) * groups_per_row + g;
                float xs = __ldg(&x_scales[xg]);
                float xb = is_group_leader ? __ldg(&x_bias[xg]) : 0.0f;
                sums[t] = fmaf((float)dot * xs + xb, sw, sums[t]);
            }
        }
    }
#endif

    #pragma unroll
    for (int t = 0; t < TM; ++t) {
        if (t < m_cnt) {
            float v = sums[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (lane == 0) {
                out[(size_t)(m0 + t) * out_dim + row] = v;
            }
        }
    }
}

__global__ void kernel_q4_gemm_dp4a_prefill_async(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    q4_gemm_dp4a_prefill_async_body<8>(
        weight_q4, scales, x_pairs, x_scales, x_bias, out, batch_m, out_dim, in_dim
    );
}

__global__ void kernel_q4_gemm_dp4a_prefill_async_m16(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    q4_gemm_dp4a_prefill_async_body<16>(
        weight_q4, scales, x_pairs, x_scales, x_bias, out, batch_m, out_dim, in_dim
    );
}

extern "C" {

int oktin_q4_gemm_dp4a_prefill_async(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const void* d_x_pairs,
    const float* d_x_scales,
    const float* d_x_bias,
    float* d_out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    if (batch_m <= 0 || out_dim <= 0 || in_dim <= 0) return 0;
    if (!d_weight_q4 || !d_scales_bf16 || !d_x_pairs || !d_x_scales || !d_x_bias || !d_out) {
        return (int)cudaErrorInvalidValue;
    }
    if ((in_dim & 63) != 0) return (int)cudaErrorInvalidValue;
    if ((((uintptr_t)d_weight_q4 & 7u) != 0u) || (((uintptr_t)d_x_pairs & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    int warps_per_block = 4;
    if (batch_m >= 16) {
        dim3 grid((out_dim + warps_per_block - 1) / warps_per_block, (batch_m + 15) / 16);
        kernel_q4_gemm_dp4a_prefill_async_m16<<<grid, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            (const int2*)d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            batch_m,
            out_dim,
            in_dim
        );
        return (int)cudaGetLastError();
    }
    dim3 grid((out_dim + warps_per_block - 1) / warps_per_block, (batch_m + 7) / 8);
    kernel_q4_gemm_dp4a_prefill_async<<<grid, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        (const int2*)d_x_pairs,
        d_x_scales,
        d_x_bias,
        d_out,
        batch_m,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

int oktin_q4_gemm_dp4a_prefill(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const void* d_x_pairs,
    const float* d_x_scales,
    const float* d_x_bias,
    float* d_out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    if (in_dim >= 512 && (in_dim & 255) == 0 && batch_m >= 8) {
        return oktin_q4_gemm_dp4a_prefill_async(
            d_weight_q4, d_scales_bf16, d_x_pairs, d_x_scales, d_x_bias,
            d_out, batch_m, out_dim, in_dim
        );
    }
    int warps_per_block = 4;
    dim3 grid((out_dim + warps_per_block - 1) / warps_per_block, (batch_m + 7) / 8);
    kernel_q4_gemm_dp4a_prefill<<<grid, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        (const int2*)d_x_pairs,
        d_x_scales,
        d_x_bias,
        d_out,
        batch_m,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_q4_gemm_prefill(
    const uint8_t* __restrict__ weight_q4,    // [out_dim, in_dim / 2]
    const __nv_bfloat16* __restrict__ scales, // [out_dim, in_dim / 64]
    const float* __restrict__ x,              // [batch_m, in_dim]
    float* __restrict__ out,                  // [batch_m, out_dim]
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= out_dim) return;

    int packed_u32 = in_dim >> 3;
    int groups_per_row = in_dim >> 6;
    const uint32_t* w_u32 = (const uint32_t*)(weight_q4 + (size_t)warp_global * (in_dim >> 1));
    const __nv_bfloat16* s_row = scales + (size_t)warp_global * groups_per_row;

    // Tile across batch tokens in chunks of 8 in registers so each weight word is loaded once
    for (int m0 = 0; m0 < batch_m; m0 += 8) {
        int m_cnt = (batch_m - m0 < 8) ? (batch_m - m0) : 8;
        float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int col4 = lane; col4 < packed_u32; col4 += 32) {
            uint32_t p = __ldg(&w_u32[col4]);
            float s = oktin_bf16_to_f32(__ldg(&s_row[col4 >> 3]));
            float w0 = (float)((int)( p        & 0x0F) - 8) * s;
            float w1 = (float)((int)((p >>  4) & 0x0F) - 8) * s;
            float w2 = (float)((int)((p >>  8) & 0x0F) - 8) * s;
            float w3 = (float)((int)((p >> 12) & 0x0F) - 8) * s;
            float w4 = (float)((int)((p >> 16) & 0x0F) - 8) * s;
            float w5 = (float)((int)((p >> 20) & 0x0F) - 8) * s;
            float w6 = (float)((int)((p >> 24) & 0x0F) - 8) * s;
            float w7 = (float)((int)((p >> 28) & 0x0F) - 8) * s;
            for (int t = 0; t < m_cnt; ++t) {
                const float4* x4 = (const float4*)(x + (size_t)(m0 + t) * in_dim);
                float4 a = __ldg(&x4[col4 * 2]);
                float4 b = __ldg(&x4[col4 * 2 + 1]);
                float acc = sums[t];
                acc = fmaf(w0, a.x, acc);
                acc = fmaf(w1, a.y, acc);
                acc = fmaf(w2, a.z, acc);
                acc = fmaf(w3, a.w, acc);
                acc = fmaf(w4, b.x, acc);
                acc = fmaf(w5, b.y, acc);
                acc = fmaf(w6, b.z, acc);
                acc = fmaf(w7, b.w, acc);
                sums[t] = acc;
            }
        }
        for (int t = 0; t < m_cnt; ++t) {
            float v = sums[t];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, offset);
            }
            if (lane == 0) {
                out[(size_t)(m0 + t) * out_dim + warp_global] = v;
            }
        }
    }
}

int oktin_q4_gemm_prefill(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const float* d_x,
    float* d_out,
    int batch_m,
    int out_dim,
    int in_dim
) {
    int warps_per_block = 4;
    int blocks = (out_dim + warps_per_block - 1) / warps_per_block;
    kernel_q4_gemm_prefill<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
        d_weight_q4,
        (const __nv_bfloat16*)d_scales_bf16,
        d_x,
        d_out,
        batch_m,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
}

// =========================================================================
// CUDA Graph-safe device-param kernels: d_params = {token_id, pos, seq_len}
// =========================================================================
__global__ void kernel_embed_lookup_bf16_g(
    const __nv_bfloat16* __restrict__ table,
    const int* __restrict__ d_params,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        int tid = d_params[0] % vocab;
        if (tid < 0) tid += vocab;
        out[i] = oktin_bf16_to_f32(table[(size_t)tid * hidden + i]);
    }
}

int oktin_embed_lookup_bf16_g(
    const void* d_table_bf16,
    const int* d_params,
    int vocab,
    int hidden,
    float* d_out
) {
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_bf16_g<<<blocks, threads, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_table_bf16, d_params, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_embed_lookup_q4_g(
    const uint8_t* __restrict__ table_q4,
    const __nv_bfloat16* __restrict__ scales_bf16,
    const int* __restrict__ d_params,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        int tid = d_params[0] % vocab;
        if (tid < 0) tid += vocab;
        int packed_per_row = hidden >> 1;
        int groups_per_row = hidden >> 6;
        uint8_t byte = table_q4[(size_t)tid * packed_per_row + (i >> 1)];
        int q = (i & 1) ? (((byte >> 4) & 0x0F) - 8) : ((byte & 0x0F) - 8);
        float s = oktin_bf16_to_f32(scales_bf16[(size_t)tid * groups_per_row + (i >> 6)]);
        out[i] = (float)q * s;
    }
}

__global__ void kernel_embed_lookup_q4(
    const uint8_t* __restrict__ table_q4,
    const __nv_bfloat16* __restrict__ scales_bf16,
    int token_id,
    int hidden,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        int tid = token_id < 0 ? 0 : token_id;
        int packed_per_row = hidden >> 1;
        int groups_per_row = hidden >> 6;
        uint8_t byte = table_q4[(size_t)tid * packed_per_row + (i >> 1)];
        int q = (i & 1) ? (((byte >> 4) & 0x0F) - 8) : ((byte & 0x0F) - 8);
        float s = oktin_bf16_to_f32(scales_bf16[(size_t)tid * groups_per_row + (i >> 6)]);
        out[i] = (float)q * s;
    }
}

int oktin_embed_lookup_q4(
    const uint8_t* d_table_q4,
    const void* d_scales_bf16,
    int token_id,
    int hidden,
    float* d_out
) {
    if (token_id < 0 || hidden <= 0) return -1;
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_q4<<<blocks, threads, 0, decode_stream()>>>(
        d_table_q4, (const __nv_bfloat16*)d_scales_bf16, token_id, hidden, d_out
    );
    return (int)cudaGetLastError();
}

int oktin_embed_lookup_q4_g(
    const uint8_t* d_table_q4,
    const void* d_scales_bf16,
    const int* d_params,
    int vocab,
    int hidden,
    float* d_out
) {
    int threads = 256;
    int blocks = (hidden + threads - 1) / threads;
    kernel_embed_lookup_q4_g<<<blocks, threads, 0, decode_stream()>>>(
        d_table_q4, (const __nv_bfloat16*)d_scales_bf16, d_params, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_bf16_g(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int seq_len = d_params[2];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16_g(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* d_params,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256) return -1;
    kernel_gqa_attention_kv_bf16_g<<<num_heads, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out,
        num_heads,
        num_kv_heads,
        head_dim,
        d_params,
        scale
    );
    return (int)cudaGetLastError();
}

__device__ __forceinline__ void oktin_attn_pack_q8_g64(
    float out_val,
    float* s_acc0, // length >= head_dim
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int h,
    int tid,
    int warp_id,
    int lane,
    int head_dim
) {
    __syncthreads();
    if (tid < head_dim) {
        s_acc0[tid] = out_val;
    }
    __syncthreads();

    int groups_per_head = head_dim >> 6;
    if (warp_id < groups_per_head) {
        int g_global = h * groups_per_head + warp_id;
        int base = warp_id * 64;
        float v0 = s_acc0[base + lane * 2];
        float v1 = s_acc0[base + lane * 2 + 1];
        float a = fmaxf(fabsf(v0), fabsf(v1));
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        }
        float qscale = a * (1.0f / 127.0f);
        float inv_scale = (a > 0.0f) ? (127.0f / a) : 0.0f;
        int q0 = __float2int_rn(v0 * inv_scale);
        int q1 = __float2int_rn(v1 * inv_scale);
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;

        int qsum = q0 + q1;
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, off);
        }
        if (lane == 0) {
            out_scales[g_global] = qscale;
            out_bias[g_global] = -8.0f * (float)qsum * qscale;
        }
        uint32_t e0 = (uint32_t)(uint8_t)(int8_t)q0;
        uint32_t o0 = (uint32_t)(uint8_t)(int8_t)q1;
        uint32_t e1 = __shfl_down_sync(0xffffffff, e0, 1);
        uint32_t e2 = __shfl_down_sync(0xffffffff, e0, 2);
        uint32_t e3 = __shfl_down_sync(0xffffffff, e0, 3);
        uint32_t o1 = __shfl_down_sync(0xffffffff, o0, 1);
        uint32_t o2 = __shfl_down_sync(0xffffffff, o0, 2);
        uint32_t o3 = __shfl_down_sync(0xffffffff, o0, 3);
        if ((lane & 3) == 0) {
            uint32_t xe = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            uint32_t xo = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            out_pairs[(size_t)g_global * 8 + (lane >> 2)] = make_int2((int)xe, (int)xo);
        }
    }
}

// Fused GQA attention + Q8_G64 quantization (for head_dim == 64, 128, 192, or 256; 1..=4 groups/head).
// Eliminates global write/read of d_attn and removes 28-36 kernel launches per token.
__global__ void kernel_gqa_attention_kv_bf16_q8_g(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    if (h >= num_heads) return;

    int seq_len = d_params[2];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    float out_val = 0.0f;
    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out_val = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
    oktin_attn_pack_q8_g64(
        out_val, s_acc[0], out_pairs, out_scales, out_bias, h, tid, warp_id, lane, head_dim
    );
}

int oktin_gqa_attention_kv_bf16_q8_g(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* d_params,
    float scale
) {
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 63) != 0) return -1;
    kernel_gqa_attention_kv_bf16_q8_g<<<num_heads, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        (int2*)d_out_pairs,
        d_out_scales,
        d_out_bias,
        num_heads,
        num_kv_heads,
        head_dim,
        d_params,
        scale
    );
    return (int)cudaGetLastError();
}

// =========================================================================
// High-throughput DP4A Q4xQ8, Fused Layer Kernels, Multi-Block Argmax,
// Pinned Host Memory, and True Batched GPU Prefill Kernels
// =========================================================================

int oktin_cuda_host_alloc(void** host_ptr, size_t bytes) {
    return (int)cudaMallocHost(host_ptr, bytes);
}

int oktin_cuda_host_free(void* host_ptr) {
    return host_ptr ? (int)cudaFreeHost(host_ptr) : 0;
}

// 13. quantize_q8_g64: quantize FP32 vector [n] (n % 64 == 0) into de-interleaved int2 pairs
// plus per-group scale and precomputed bias (-8 * sum(q) * scale) to eliminate -8 in inner DP4A loop.
__global__ void kernel_quantize_q8_g64(
    const float* __restrict__ x,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int n_groups
) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    int t = threadIdx.x; // 0..63
    int lane = t & 31;
    int wid = t >> 5;

    float v = x[(size_t)g * 64 + t];
    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
    }
    __shared__ float s_max[2];
    __shared__ int s_sum[2];
    __shared__ int8_t s_q[64];

    if (lane == 0) s_max[wid] = a;
    __syncthreads();

    float max_abs = fmaxf(s_max[0], s_max[1]);
    float scale = max_abs * (1.0f / 127.0f);
    float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    s_q[t] = (int8_t)q;

    int qsum = q;
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffff, qsum, off);
    }
    if (lane == 0) s_sum[wid] = qsum;
    __syncthreads();

    if (t == 0) {
        out_scales[g] = scale;
        out_bias[g] = -8.0f * (float)(s_sum[0] + s_sum[1]) * scale;
    }
    if (t < 8) {
        int b = t * 8;
        uint32_t xe = ((uint32_t)(uint8_t)s_q[b + 0])
                    | ((uint32_t)(uint8_t)s_q[b + 2] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 4] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 6] << 24);
        uint32_t xo = ((uint32_t)(uint8_t)s_q[b + 1])
                    | ((uint32_t)(uint8_t)s_q[b + 3] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 5] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 7] << 24);
        out_pairs[(size_t)g * 8 + t] = make_int2((int)xe, (int)xo);
    }
}

int oktin_quantize_q8_g64(
    const float* d_x,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int n
) {
    int n_groups = n >> 6;
    if (n_groups <= 0) return 0;
    kernel_quantize_q8_g64<<<n_groups, 64, 0, decode_stream()>>>(
        d_x, (int2*)d_out_pairs, d_out_scales, d_out_bias, n_groups
    );
    return (int)cudaGetLastError();
}

__device__ __forceinline__ int oktin_dp4a_q4_u64(uint2 p, int4 xv) {
    int dot = oktin_dp4a((int)(p.x & 0x0F0F0F0Fu), xv.x, 0);
    dot = oktin_dp4a((int)((p.x >> 4) & 0x0F0F0F0Fu), xv.y, dot);
    dot = oktin_dp4a((int)(p.y & 0x0F0F0F0Fu), xv.z, dot);
    dot = oktin_dp4a((int)((p.y >> 4) & 0x0F0F0F0Fu), xv.w, dot);
    return dot;
}

__device__ __forceinline__ int oktin_dp4a_q4_u128(uint4 p, int4 xva, int4 xvb) {
    int dot = oktin_dp4a((int)(p.x & 0x0F0F0F0Fu), xva.x, 0);
    dot = oktin_dp4a((int)((p.x >> 4) & 0x0F0F0F0Fu), xva.y, dot);
    dot = oktin_dp4a((int)(p.y & 0x0F0F0F0Fu), xva.z, dot);
    dot = oktin_dp4a((int)((p.y >> 4) & 0x0F0F0F0Fu), xva.w, dot);
    dot = oktin_dp4a((int)(p.z & 0x0F0F0F0Fu), xvb.x, dot);
    dot = oktin_dp4a((int)((p.z >> 4) & 0x0F0F0F0Fu), xvb.y, dot);
    dot = oktin_dp4a((int)(p.w & 0x0F0F0F0Fu), xvb.z, dot);
    dot = oktin_dp4a((int)((p.w >> 4) & 0x0F0F0F0Fu), xvb.w, dot);
    return dot;
}

// 14. q4_gemv_dp4a: 2-rows-per-warp 64-bit vectorized (uint2 = 16 weights/iter) INT8 DP4A GEMV
// with optional fused BF16 bias. Achieves 100% warp lane utilization on hidden=1536 & 2048.
__global__ void kernel_q4_gemv_dp4a(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias, // nullable
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 2;
    if (row0 >= out_dim) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < out_dim);

    int packed_u64 = in_dim >> 4; // 8 bytes = 16 weights per uint2
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint2* w0 = (const uint2*)(weight_q4 + (size_t)row0 * row_bytes);
    const __nv_bfloat16* s0 = scales + (size_t)row0 * groups_per_row;
    const uint2* w1 = has_row1 ? (const uint2*)(weight_q4 + (size_t)row1 * row_bytes) : w0;
    const __nv_bfloat16* s1 = has_row1 ? (scales + (size_t)row1 * groups_per_row) : s0;
    const int4* x_i4 = (const int4*)x_pairs; // 16 bytes = 2x int2 = 16 INT8 activations

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    bool is_group_leader = ((lane & 3) == 0);

    int full_u64 = packed_u64 & ~31;
    for (int col8 = lane; col8 < full_u64; col8 += 32) {
        int g = col8 >> 2; // 4 lanes share one 64-weight group
        int4 xv = __ldg(&x_i4[col8]);
        int dot0 = oktin_dp4a_q4_u64(__ldg(&w0[col8]), xv);
        dot0 += __shfl_down_sync(0xffffffff, dot0, 2);
        dot0 += __shfl_down_sync(0xffffffff, dot0, 1);
        int dot1 = 0;
        if (has_row1) {
            dot1 = oktin_dp4a_q4_u64(__ldg(&w1[col8]), xv);
            dot1 += __shfl_down_sync(0xffffffff, dot1, 2);
            dot1 += __shfl_down_sync(0xffffffff, dot1, 1);
        }
        if (is_group_leader) {
            float xs = __ldg(&x_scales[g]);
            float xb = __ldg(&x_bias[g]);
            float sw0 = oktin_bf16_to_f32(__ldg(&s0[g]));
            sum0 = fmaf((float)dot0 * xs + xb, sw0, sum0);
            if (has_row1) {
                float sw1 = oktin_bf16_to_f32(__ldg(&s1[g]));
                sum1 = fmaf((float)dot1 * xs + xb, sw1, sum1);
            }
        }
    }
    for (int col8 = full_u64 + lane; col8 < packed_u64; col8 += 32) {
        int g = col8 >> 2;
        int4 xv = __ldg(&x_i4[col8]);
        float xs = __ldg(&x_scales[g]);
        float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;
        int dot0 = oktin_dp4a_q4_u64(__ldg(&w0[col8]), xv);
        float sw0 = oktin_bf16_to_f32(__ldg(&s0[g]));
        sum0 = fmaf((float)dot0 * xs + xb, sw0, sum0);
        if (has_row1) {
            int dot1 = oktin_dp4a_q4_u64(__ldg(&w1[col8]), xv);
            float sw1 = oktin_bf16_to_f32(__ldg(&s1[g]));
            sum1 = fmaf((float)dot1 * xs + xb, sw1, sum1);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, off);
        sum1 += __shfl_down_sync(0xffffffff, sum1, off);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += oktin_bf16_to_f32(__ldg(&bias[row0]));
            if (has_row1) sum1 += oktin_bf16_to_f32(__ldg(&bias[row1]));
        }
        out[row0] = sum0;
        if (has_row1) out[row1] = sum1;
    }
}

// 128-bit (uint4) coalesced Q4_G64 x Q8_G64 DP4A GEMV: 32 Q4 weights per load.
__global__ void kernel_q4_gemv_dp4a_u128(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias, // nullable
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 2;
    if (row0 >= out_dim) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < out_dim);

    int packed_u128 = in_dim >> 5; // 16 bytes = 32 weights per uint4
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint4* w0 = (const uint4*)(weight_q4 + (size_t)row0 * row_bytes);
    const __nv_bfloat16* s0 = scales + (size_t)row0 * groups_per_row;
    const uint4* w1 = has_row1 ? (const uint4*)(weight_q4 + (size_t)row1 * row_bytes) : w0;
    const __nv_bfloat16* s1 = has_row1 ? (scales + (size_t)row1 * groups_per_row) : s0;
    const int4* x_i4 = (const int4*)x_pairs;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    bool is_group_leader = ((lane & 1) == 0);

    for (int base = 0; base < packed_u128; base += 32) {
        int col16 = base + lane;
        bool active = (col16 < packed_u128);
        int dot0 = 0;
        int dot1 = 0;
        if (active) {
            int col8_a = col16 * 2;
            int4 xva = __ldg(&x_i4[col8_a]);
            int4 xvb = __ldg(&x_i4[col8_a + 1]);
            dot0 = oktin_dp4a_q4_u128(__ldg(&w0[col16]), xva, xvb);
            if (has_row1) {
                dot1 = oktin_dp4a_q4_u128(__ldg(&w1[col16]), xva, xvb);
            }
        }
        dot0 += __shfl_down_sync(0xffffffff, dot0, 1);
        if (has_row1) {
            dot1 += __shfl_down_sync(0xffffffff, dot1, 1);
        }
        if (active && is_group_leader) {
            int g = col16 >> 1; // 2 lanes share one 64-weight group
            float xs = __ldg(&x_scales[g]);
            float xb = __ldg(&x_bias[g]);
            float sw0 = oktin_bf16_to_f32(__ldg(&s0[g]));
            sum0 = fmaf((float)dot0 * xs + xb, sw0, sum0);
            if (has_row1) {
                float sw1 = oktin_bf16_to_f32(__ldg(&s1[g]));
                sum1 = fmaf((float)dot1 * xs + xb, sw1, sum1);
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, off);
        sum1 += __shfl_down_sync(0xffffffff, sum1, off);
    }
    if (lane == 0) {
        if (bias != nullptr) {
            sum0 += oktin_bf16_to_f32(__ldg(&bias[row0]));
            if (has_row1) sum1 += oktin_bf16_to_f32(__ldg(&bias[row1]));
        }
        out[row0] = sum0;
        if (has_row1) out[row1] = sum1;
    }
#endif
}

// SMEM x-cached 4-rows/warp DP4A lm_head (out_dim >= 32768 && in_dim <= 8192, 9 KiB SMEM).
// Gated to sm_61+ (hardware __dp4a) so sm_50 incurs zero fatbin/register bloat.
__global__ void kernel_q4_gemv_dp4a_lmhead_smem(
    const uint8_t* __restrict__ weight_q4,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int out_dim,
    int in_dim
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
    __shared__ int4 s_x[512];     // up to in_dim = 8192 (8 KiB)
    __shared__ float s_xs[128];   // 512 B
    __shared__ float s_xb[128];   // 512 B

    int tid = threadIdx.x;
    int n_i4 = in_dim >> 4;
    int groups_per_row = in_dim >> 6;
    const int4* x_i4 = (const int4*)x_pairs;
    for (int i = tid; i < n_i4; i += blockDim.x) {
        s_x[i] = __ldg(&x_i4[i]);
    }
    for (int i = tid; i < groups_per_row; i += blockDim.x) {
        s_xs[i] = __ldg(&x_scales[i]);
        s_xb[i] = __ldg(&x_bias[i]);
    }
    __syncthreads();

    int warp_global = (blockIdx.x * blockDim.x + tid) >> 5;
    int lane = tid & 31;
    int row0 = warp_global * 4;
    if (row0 >= out_dim) return;

    int packed_u128 = in_dim >> 5;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint4* w_ptr[4];
    const __nv_bfloat16* s_ptr[4];
    bool has_r[4];
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int rr = row0 + r;
        has_r[r] = (rr < out_dim);
        int cr = has_r[r] ? rr : row0;
        w_ptr[r] = (const uint4*)(weight_q4 + (size_t)cr * row_bytes);
        s_ptr[r] = scales + (size_t)cr * groups_per_row;
    }

    bool is_group_leader = ((lane & 1) == 0);
    for (int base = 0; base < packed_u128; base += 32) {
        int col16 = base + lane;
        bool active = (col16 < packed_u128);
        int d[4] = {0, 0, 0, 0};
        if (active) {
            int col8_a = col16 * 2;
            int4 xva = s_x[col8_a];
            int4 xvb = s_x[col8_a + 1];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r == 0 || has_r[r]) {
                    d[r] = oktin_dp4a_q4_u128(__ldg(&w_ptr[r][col16]), xva, xvb);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            d[r] += __shfl_down_sync(0xffffffff, d[r], 1);
        }
        if (active && is_group_leader) {
            int g = col16 >> 1;
            float xs = s_xs[g];
            float xb = s_xb[g];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r == 0 || has_r[r]) {
                    sum[r] = fmaf((float)d[r] * xs + xb, oktin_bf16_to_f32(__ldg(&s_ptr[r][g])), sum[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        for (int off = 16; off > 0; off >>= 1) {
            sum[r] += __shfl_down_sync(0xffffffff, sum[r], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (has_r[r]) {
                float v = sum[r];
                if (bias != nullptr) v += oktin_bf16_to_f32(__ldg(&bias[row0 + r]));
                out[row0 + r] = v;
            }
        }
    }
#endif
}

int oktin_q4_gemv_dp4a(
    const uint8_t* d_weight_q4,
    const void* d_scales_bf16,
    const void* d_bias_bf16,
    const void* d_x_pairs,
    const float* d_x_scales,
    const float* d_x_bias,
    float* d_out,
    int out_dim,
    int in_dim
) {
    if (out_dim <= 0 || in_dim == 0) return 0;
    if (in_dim < 0 || (in_dim & 63) != 0) return (int)cudaErrorInvalidValue;
    // Hard preconditions: int4 loads require 16B-aligned d_x_pairs; uint2 fallback requires 8B weights.
    if ((((uintptr_t)d_x_pairs) & 15u) != 0u || (((uintptr_t)d_weight_q4) & 7u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    int warps_per_block = 4;
    bool w_aligned16 = (((uintptr_t)d_weight_q4) & 15u) == 0u;
    bool can_u128 = oktin_device_has_dp4a() && w_aligned16 && oktin_q4_use_u128(in_dim);
    // Dispatch SMEM x-cached 4-rows/warp kernel for large lm_head on sm_61+
    if (can_u128 && out_dim >= 32768 && in_dim <= 8192) {
        int warps_needed = (out_dim + 3) / 4;
        int blocks = (warps_needed + warps_per_block - 1) / warps_per_block;
        kernel_q4_gemv_dp4a_lmhead_smem<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            (const __nv_bfloat16*)d_bias_bf16,
            (const int2*)d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            out_dim,
            in_dim
        );
        return (int)cudaGetLastError();
    }
    int warps_needed = (out_dim + 1) / 2;
    int blocks = (warps_needed + warps_per_block - 1) / warps_per_block;
    // Dispatch u128 only on sm_61+ (hardware __dp4a) for multiples of 1024 or large inner dims (>= 4096).
    if (can_u128) {
        kernel_q4_gemv_dp4a_u128<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            (const __nv_bfloat16*)d_bias_bf16,
            (const int2*)d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            out_dim,
            in_dim
        );
    } else {
        kernel_q4_gemv_dp4a<<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            d_weight_q4,
            (const __nv_bfloat16*)d_scales_bf16,
            (const __nv_bfloat16*)d_bias_bf16,
            (const int2*)d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            out_dim,
            in_dim
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// 15. q4_gemv_qkv_dp4a: fused Q + K + V projection + optional biases in a single launch.
// Warps are assigned per matrix segment so odd q_dim / kv_dim never skip K[0] or V[0].
template <bool USE_U128>
__global__ void kernel_q4_gemv_qkv_dp4a_impl(
    const uint8_t* __restrict__ qw, const __nv_bfloat16* __restrict__ qs, const __nv_bfloat16* __restrict__ qb,
    const uint8_t* __restrict__ kw, const __nv_bfloat16* __restrict__ ks, const __nv_bfloat16* __restrict__ kb,
    const uint8_t* __restrict__ vw, const __nv_bfloat16* __restrict__ vs, const __nv_bfloat16* __restrict__ vb,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    int q_dim,
    int kv_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int q_warps = (q_dim > 0) ? ((q_dim + 1) >> 1) : 0;
    int kv_warps = (kv_dim > 0) ? ((kv_dim + 1) >> 1) : 0;
    int total_warps = q_warps + kv_warps + kv_warps;
    if (warp_global >= total_warps) return;

    const uint8_t* w_base;
    const __nv_bfloat16* s_base;
    const __nv_bfloat16* b_base;
    float* out_base;
    int local_row;
    int local_dim;
    if (warp_global < q_warps) {
        w_base = qw; s_base = qs; b_base = qb; out_base = d_q;
        local_row = warp_global * 2; local_dim = q_dim;
    } else if (warp_global < q_warps + kv_warps) {
        w_base = kw; s_base = ks; b_base = kb; out_base = d_k;
        local_row = (warp_global - q_warps) * 2; local_dim = kv_dim;
    } else {
        w_base = vw; s_base = vs; b_base = vb; out_base = d_v;
        local_row = (warp_global - q_warps - kv_warps) * 2; local_dim = kv_dim;
    }
    int local_row1 = local_row + 1;
    bool has_row1 = (local_row1 < local_dim);

    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint8_t* w0_bytes = w_base + (size_t)local_row * row_bytes;
    const __nv_bfloat16* s0 = s_base + (size_t)local_row * groups_per_row;
    const uint8_t* w1_bytes = has_row1 ? (w_base + (size_t)local_row1 * row_bytes) : w0_bytes;
    const __nv_bfloat16* s1 = has_row1 ? (s_base + (size_t)local_row1 * groups_per_row) : s0;
    const int4* x_i4 = (const int4*)x_pairs;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if constexpr (USE_U128) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
        int packed_u128 = in_dim >> 5;
        const uint4* w0 = (const uint4*)w0_bytes;
        const uint4* w1 = (const uint4*)w1_bytes;
        bool is_group_leader = ((lane & 1) == 0);
        for (int base = 0; base < packed_u128; base += 32) {
            int col16 = base + lane;
            bool active = (col16 < packed_u128);
            int dot0 = 0;
            int dot1 = 0;
            if (active) {
                int col8_a = col16 * 2;
                int4 xva = __ldg(&x_i4[col8_a]);
                int4 xvb = __ldg(&x_i4[col8_a + 1]);
                dot0 = oktin_dp4a_q4_u128(__ldg(&w0[col16]), xva, xvb);
                if (has_row1) {
                    dot1 = oktin_dp4a_q4_u128(__ldg(&w1[col16]), xva, xvb);
                }
            }
            dot0 += __shfl_down_sync(0xffffffff, dot0, 1);
            if (has_row1) {
                dot1 += __shfl_down_sync(0xffffffff, dot1, 1);
            }
            if (active && is_group_leader) {
                int g = col16 >> 1;
                float xs = __ldg(&x_scales[g]);
                float xb = __ldg(&x_bias[g]);
                sum0 = fmaf((float)dot0 * xs + xb, oktin_bf16_to_f32(__ldg(&s0[g])), sum0);
                if (has_row1) {
                    sum1 = fmaf((float)dot1 * xs + xb, oktin_bf16_to_f32(__ldg(&s1[g])), sum1);
                }
            }
        }
#endif
    } else {
        int packed_u64 = in_dim >> 4;
        const uint2* w0 = (const uint2*)w0_bytes;
        const uint2* w1 = (const uint2*)w1_bytes;
        bool is_group_leader = ((lane & 3) == 0);
        for (int col8 = lane; col8 < packed_u64; col8 += 32) {
            int g = col8 >> 2;
            int4 xv = __ldg(&x_i4[col8]);
            float xs = __ldg(&x_scales[g]);
            float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;

            int dot0 = oktin_dp4a_q4_u64(__ldg(&w0[col8]), xv);
            sum0 = fmaf((float)dot0 * xs + xb, oktin_bf16_to_f32(__ldg(&s0[g])), sum0);
            if (has_row1) {
                int dot1 = oktin_dp4a_q4_u64(__ldg(&w1[col8]), xv);
                sum1 = fmaf((float)dot1 * xs + xb, oktin_bf16_to_f32(__ldg(&s1[g])), sum1);
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffff, sum0, off);
        sum1 += __shfl_down_sync(0xffffffff, sum1, off);
    }
    if (lane == 0) {
        if (b_base != nullptr) {
            sum0 += oktin_bf16_to_f32(__ldg(&b_base[local_row]));
            if (has_row1) sum1 += oktin_bf16_to_f32(__ldg(&b_base[local_row1]));
        }
        out_base[local_row] = sum0;
        if (has_row1) out_base[local_row1] = sum1;
    }
}

extern "C" {

int oktin_q4_gemv_qkv_dp4a(
    const uint8_t* qw, const void* qs, const void* qb,
    const uint8_t* kw, const void* ks, const void* kb,
    const uint8_t* vw, const void* vs, const void* vb,
    const void* d_x_pairs, const float* d_x_scales, const float* d_x_bias,
    float* d_q, float* d_k, float* d_v,
    int q_dim, int kv_dim, int in_dim
) {
    if (q_dim < 0 || kv_dim < 0 || in_dim < 0 || (in_dim & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int q_warps = (q_dim + 1) >> 1;
    int kv_warps = (kv_dim + 1) >> 1;
    int total_warps = q_warps + kv_warps + kv_warps;
    if (total_warps <= 0 || in_dim == 0) return 0;
    // Hard preconditions: int4 loads require 16B-aligned d_x_pairs; uint2 fallback requires 8B weights.
    if ((((uintptr_t)d_x_pairs) & 15u) != 0u
        || ((((uintptr_t)qw) | ((uintptr_t)kw) | ((uintptr_t)vw)) & 7u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    int warps_per_block = 4;
    int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    bool w_aligned16 = ((((uintptr_t)qw) | ((uintptr_t)kw) | ((uintptr_t)vw)) & 15u) == 0u;
    if (oktin_device_has_dp4a() && w_aligned16 && oktin_q4_use_u128(in_dim)) {
        kernel_q4_gemv_qkv_dp4a_impl<true><<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            qw, (const __nv_bfloat16*)qs, (const __nv_bfloat16*)qb,
            kw, (const __nv_bfloat16*)ks, (const __nv_bfloat16*)kb,
            vw, (const __nv_bfloat16*)vs, (const __nv_bfloat16*)vb,
            (const int2*)d_x_pairs, d_x_scales, d_x_bias,
            d_q, d_k, d_v, q_dim, kv_dim, in_dim
        );
    } else {
        kernel_q4_gemv_qkv_dp4a_impl<false><<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            qw, (const __nv_bfloat16*)qs, (const __nv_bfloat16*)qb,
            kw, (const __nv_bfloat16*)ks, (const __nv_bfloat16*)kb,
            vw, (const __nv_bfloat16*)vs, (const __nv_bfloat16*)vb,
            (const int2*)d_x_pairs, d_x_scales, d_x_bias,
            d_q, d_k, d_v, q_dim, kv_dim, in_dim
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// 16. q4_gemv_swiglu_dp4a: fused gate_proj + up_proj + SiLU(gate)*up (2 rows/warp) in ONE kernel!
template <bool USE_U128>
__global__ void kernel_q4_gemv_swiglu_dp4a_impl(
    const uint8_t* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ up_s,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    float* __restrict__ out,
    int inter_dim,
    int in_dim
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_global * 2;
    if (row0 >= inter_dim) return;
    int row1 = row0 + 1;
    bool has_row1 = (row1 < inter_dim);

    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const uint8_t* wg0_b = gate_w + (size_t)row0 * row_bytes;
    const __nv_bfloat16* sg0 = gate_s + (size_t)row0 * groups_per_row;
    const uint8_t* wu0_b = up_w + (size_t)row0 * row_bytes;
    const __nv_bfloat16* su0 = up_s + (size_t)row0 * groups_per_row;
    const uint8_t* wg1_b = has_row1 ? (gate_w + (size_t)row1 * row_bytes) : wg0_b;
    const __nv_bfloat16* sg1 = has_row1 ? (gate_s + (size_t)row1 * groups_per_row) : sg0;
    const uint8_t* wu1_b = has_row1 ? (up_w + (size_t)row1 * row_bytes) : wu0_b;
    const __nv_bfloat16* su1 = has_row1 ? (up_s + (size_t)row1 * groups_per_row) : su0;
    const int4* x_i4 = (const int4*)x_pairs;

    float sum_g0 = 0.0f;
    float sum_u0 = 0.0f;
    float sum_g1 = 0.0f;
    float sum_u1 = 0.0f;
    if constexpr (USE_U128) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
        int packed_u128 = in_dim >> 5;
        const uint4* wg0 = (const uint4*)wg0_b;
        const uint4* wu0 = (const uint4*)wu0_b;
        const uint4* wg1 = (const uint4*)wg1_b;
        const uint4* wu1 = (const uint4*)wu1_b;
        bool is_group_leader = ((lane & 1) == 0);
        for (int base = 0; base < packed_u128; base += 32) {
            int col16 = base + lane;
            bool active = (col16 < packed_u128);
            int dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
            if (active) {
                int col8_a = col16 * 2;
                int4 xva = __ldg(&x_i4[col8_a]);
                int4 xvb = __ldg(&x_i4[col8_a + 1]);
                dg0 = oktin_dp4a_q4_u128(__ldg(&wg0[col16]), xva, xvb);
                du0 = oktin_dp4a_q4_u128(__ldg(&wu0[col16]), xva, xvb);
                if (has_row1) {
                    dg1 = oktin_dp4a_q4_u128(__ldg(&wg1[col16]), xva, xvb);
                    du1 = oktin_dp4a_q4_u128(__ldg(&wu1[col16]), xva, xvb);
                }
            }
            dg0 += __shfl_down_sync(0xffffffff, dg0, 1);
            du0 += __shfl_down_sync(0xffffffff, du0, 1);
            if (has_row1) {
                dg1 += __shfl_down_sync(0xffffffff, dg1, 1);
                du1 += __shfl_down_sync(0xffffffff, du1, 1);
            }
            if (active && is_group_leader) {
                int g = col16 >> 1;
                float xs = __ldg(&x_scales[g]);
                float xb = __ldg(&x_bias[g]);
                sum_g0 = fmaf((float)dg0 * xs + xb, oktin_bf16_to_f32(__ldg(&sg0[g])), sum_g0);
                sum_u0 = fmaf((float)du0 * xs + xb, oktin_bf16_to_f32(__ldg(&su0[g])), sum_u0);
                if (has_row1) {
                    sum_g1 = fmaf((float)dg1 * xs + xb, oktin_bf16_to_f32(__ldg(&sg1[g])), sum_g1);
                    sum_u1 = fmaf((float)du1 * xs + xb, oktin_bf16_to_f32(__ldg(&su1[g])), sum_u1);
                }
            }
        }
#endif
    } else {
        int packed_u64 = in_dim >> 4;
        const uint2* wg0 = (const uint2*)wg0_b;
        const uint2* wu0 = (const uint2*)wu0_b;
        const uint2* wg1 = (const uint2*)wg1_b;
        const uint2* wu1 = (const uint2*)wu1_b;
        bool is_group_leader = ((lane & 3) == 0);
        for (int col8 = lane; col8 < packed_u64; col8 += 32) {
            int g = col8 >> 2;
            int4 xv = __ldg(&x_i4[col8]);
            float xs = __ldg(&x_scales[g]);
            float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;

            int dg0 = oktin_dp4a_q4_u64(__ldg(&wg0[col8]), xv);
            sum_g0 = fmaf((float)dg0 * xs + xb, oktin_bf16_to_f32(__ldg(&sg0[g])), sum_g0);
            int du0 = oktin_dp4a_q4_u64(__ldg(&wu0[col8]), xv);
            sum_u0 = fmaf((float)du0 * xs + xb, oktin_bf16_to_f32(__ldg(&su0[g])), sum_u0);
            if (has_row1) {
                int dg1 = oktin_dp4a_q4_u64(__ldg(&wg1[col8]), xv);
                sum_g1 = fmaf((float)dg1 * xs + xb, oktin_bf16_to_f32(__ldg(&sg1[g])), sum_g1);
                int du1 = oktin_dp4a_q4_u64(__ldg(&wu1[col8]), xv);
                sum_u1 = fmaf((float)du1 * xs + xb, oktin_bf16_to_f32(__ldg(&su1[g])), sum_u1);
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        sum_g0 += __shfl_down_sync(0xffffffff, sum_g0, off);
        sum_u0 += __shfl_down_sync(0xffffffff, sum_u0, off);
        sum_g1 += __shfl_down_sync(0xffffffff, sum_g1, off);
        sum_u1 += __shfl_down_sync(0xffffffff, sum_u1, off);
    }
    if (lane == 0) {
        float silu_g0 = sum_g0 / (1.0f + __expf(-sum_g0));
        out[row0] = silu_g0 * sum_u0;
        if (has_row1) {
            float silu_g1 = sum_g1 / (1.0f + __expf(-sum_g1));
            out[row1] = silu_g1 * sum_u1;
        }
    }
}

extern "C" {

int oktin_q4_gemv_swiglu_dp4a(
    const uint8_t* gate_w, const void* gate_s,
    const uint8_t* up_w, const void* up_s,
    const void* d_x_pairs, const float* d_x_scales, const float* d_x_bias,
    float* d_out, int inter_dim, int in_dim
) {
    if (inter_dim <= 0 || in_dim == 0) return 0;
    if (in_dim < 0 || (in_dim & 63) != 0) return (int)cudaErrorInvalidValue;
    // Hard preconditions: int4 loads require 16B-aligned d_x_pairs; uint2 fallback requires 8B weights.
    if ((((uintptr_t)d_x_pairs) & 15u) != 0u
        || ((((uintptr_t)gate_w) | ((uintptr_t)up_w)) & 7u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    int warps_needed = (inter_dim + 1) / 2;
    int warps_per_block = 4;
    int blocks = (warps_needed + warps_per_block - 1) / warps_per_block;
    bool w_aligned16 = ((((uintptr_t)gate_w) | ((uintptr_t)up_w)) & 15u) == 0u;
    if (oktin_device_has_dp4a() && w_aligned16 && oktin_q4_use_u128(in_dim)) {
        kernel_q4_gemv_swiglu_dp4a_impl<true><<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            gate_w, (const __nv_bfloat16*)gate_s,
            up_w, (const __nv_bfloat16*)up_s,
            (const int2*)d_x_pairs, d_x_scales, d_x_bias,
            d_out, inter_dim, in_dim
        );
    } else {
        kernel_q4_gemv_swiglu_dp4a_impl<false><<<blocks, warps_per_block * 32, 0, decode_stream()>>>(
            gate_w, (const __nv_bfloat16*)gate_s,
            up_w, (const __nv_bfloat16*)up_s,
            (const int2*)d_x_pairs, d_x_scales, d_x_bias,
            d_out, inter_dim, in_dim
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// 16b. Fused gate_proj + up_proj + SiLU(gate)*up -> Q8_G64 output quantization in ONE kernel!
// 1 block (256 threads = 8 warps) computes 1 exact Q8_G64 group (64 consecutive inter_dim rows),
// eliminating both the intermediate FP32 d_gate round-trip and separate oktin_quantize_q8_g64 launch.
template <bool USE_U128>
__global__ void kernel_q4_gemv_swiglu_q8_dp4a_impl(
    const uint8_t* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ gate_s,
    const uint8_t* __restrict__ up_w,
    const __nv_bfloat16* __restrict__ up_s,
    const int2* __restrict__ x_pairs,
    const float* __restrict__ x_scales,
    const float* __restrict__ x_bias,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int inter_dim,
    int in_dim
) {
    int g_out = blockIdx.x;
    int base_row = g_out * 64;
    if (base_row >= inter_dim) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;  // 0..31

    __shared__ float s_y[64];
    int groups_per_row = in_dim >> 6;
    size_t row_bytes = (size_t)(in_dim >> 1);
    const int4* x_i4 = (const int4*)x_pairs;

    for (int it = 0; it < 4; ++it) {
        int local0 = wid * 8 + it * 2;
        int row0 = base_row + local0;
        int row1 = row0 + 1;
        const uint8_t* wg0_b = gate_w + (size_t)row0 * row_bytes;
        const __nv_bfloat16* sg0 = gate_s + (size_t)row0 * groups_per_row;
        const uint8_t* wu0_b = up_w + (size_t)row0 * row_bytes;
        const __nv_bfloat16* su0 = up_s + (size_t)row0 * groups_per_row;
        const uint8_t* wg1_b = gate_w + (size_t)row1 * row_bytes;
        const __nv_bfloat16* sg1 = gate_s + (size_t)row1 * groups_per_row;
        const uint8_t* wu1_b = up_w + (size_t)row1 * row_bytes;
        const __nv_bfloat16* su1 = up_s + (size_t)row1 * groups_per_row;

        float sum_g0 = 0.0f, sum_u0 = 0.0f, sum_g1 = 0.0f, sum_u1 = 0.0f;
        if constexpr (USE_U128) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
            int packed_u128 = in_dim >> 5;
            const uint4* wg0 = (const uint4*)wg0_b;
            const uint4* wu0 = (const uint4*)wu0_b;
            const uint4* wg1 = (const uint4*)wg1_b;
            const uint4* wu1 = (const uint4*)wu1_b;
            bool is_group_leader = ((lane & 1) == 0);
            for (int base = 0; base < packed_u128; base += 32) {
                int col16 = base + lane;
                bool active = (col16 < packed_u128);
                int dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
                if (active) {
                    int col8_a = col16 * 2;
                    int4 xva = __ldg(&x_i4[col8_a]);
                    int4 xvb = __ldg(&x_i4[col8_a + 1]);
                    dg0 = oktin_dp4a_q4_u128(__ldg(&wg0[col16]), xva, xvb);
                    du0 = oktin_dp4a_q4_u128(__ldg(&wu0[col16]), xva, xvb);
                    dg1 = oktin_dp4a_q4_u128(__ldg(&wg1[col16]), xva, xvb);
                    du1 = oktin_dp4a_q4_u128(__ldg(&wu1[col16]), xva, xvb);
                }
                dg0 += __shfl_down_sync(0xffffffff, dg0, 1);
                du0 += __shfl_down_sync(0xffffffff, du0, 1);
                dg1 += __shfl_down_sync(0xffffffff, dg1, 1);
                du1 += __shfl_down_sync(0xffffffff, du1, 1);
                if (active && is_group_leader) {
                    int g = col16 >> 1;
                    float xs = __ldg(&x_scales[g]);
                    float xb = __ldg(&x_bias[g]);
                    sum_g0 = fmaf((float)dg0 * xs + xb, oktin_bf16_to_f32(__ldg(&sg0[g])), sum_g0);
                    sum_u0 = fmaf((float)du0 * xs + xb, oktin_bf16_to_f32(__ldg(&su0[g])), sum_u0);
                    sum_g1 = fmaf((float)dg1 * xs + xb, oktin_bf16_to_f32(__ldg(&sg1[g])), sum_g1);
                    sum_u1 = fmaf((float)du1 * xs + xb, oktin_bf16_to_f32(__ldg(&su1[g])), sum_u1);
                }
            }
#endif
        } else {
            int packed_u64 = in_dim >> 4;
            const uint2* wg0 = (const uint2*)wg0_b;
            const uint2* wu0 = (const uint2*)wu0_b;
            const uint2* wg1 = (const uint2*)wg1_b;
            const uint2* wu1 = (const uint2*)wu1_b;
            bool is_group_leader = ((lane & 3) == 0);
            for (int col8 = lane; col8 < packed_u64; col8 += 32) {
                int g = col8 >> 2;
                int4 xv = __ldg(&x_i4[col8]);
                float xs = __ldg(&x_scales[g]);
                float xb = is_group_leader ? __ldg(&x_bias[g]) : 0.0f;
                int dg0 = oktin_dp4a_q4_u64(__ldg(&wg0[col8]), xv);
                sum_g0 = fmaf((float)dg0 * xs + xb, oktin_bf16_to_f32(__ldg(&sg0[g])), sum_g0);
                int du0 = oktin_dp4a_q4_u64(__ldg(&wu0[col8]), xv);
                sum_u0 = fmaf((float)du0 * xs + xb, oktin_bf16_to_f32(__ldg(&su0[g])), sum_u0);
                int dg1 = oktin_dp4a_q4_u64(__ldg(&wg1[col8]), xv);
                sum_g1 = fmaf((float)dg1 * xs + xb, oktin_bf16_to_f32(__ldg(&sg1[g])), sum_g1);
                int du1 = oktin_dp4a_q4_u64(__ldg(&wu1[col8]), xv);
                sum_u1 = fmaf((float)du1 * xs + xb, oktin_bf16_to_f32(__ldg(&su1[g])), sum_u1);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            sum_g0 += __shfl_down_sync(0xffffffff, sum_g0, off);
            sum_u0 += __shfl_down_sync(0xffffffff, sum_u0, off);
            sum_g1 += __shfl_down_sync(0xffffffff, sum_g1, off);
            sum_u1 += __shfl_down_sync(0xffffffff, sum_u1, off);
        }
        if (lane == 0) {
            s_y[local0]     = (sum_g0 / (1.0f + __expf(-sum_g0))) * sum_u0;
            s_y[local0 + 1] = (sum_g1 / (1.0f + __expf(-sum_g1))) * sum_u1;
        }
    }
    __syncthreads();

    __shared__ float s_max[2];
    __shared__ int s_sum[2];
    __shared__ int8_t s_q[64];
    if (tid < 64) {
        float v = s_y[tid];
        float a = fabsf(v);
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        }
        if (lane == 0) s_max[wid] = a;
    }
    __syncthreads();

    if (tid < 64) {
        float max_abs = fmaxf(s_max[0], s_max[1]);
        float inv_scale = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;
        int q = __float2int_rn(s_y[tid] * inv_scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        s_q[tid] = (int8_t)q;
        int qsum = q;
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, off);
        }
        if (lane == 0) s_sum[wid] = qsum;
    }
    __syncthreads();

    if (tid == 0) {
        float max_abs = fmaxf(s_max[0], s_max[1]);
        float scale = max_abs * (1.0f / 127.0f);
        out_scales[g_out] = scale;
        out_bias[g_out] = -8.0f * (float)(s_sum[0] + s_sum[1]) * scale;
    }
    if (tid < 8) {
        int b = tid * 8;
        uint32_t xe = ((uint32_t)(uint8_t)s_q[b + 0])
                    | ((uint32_t)(uint8_t)s_q[b + 2] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 4] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 6] << 24);
        uint32_t xo = ((uint32_t)(uint8_t)s_q[b + 1])
                    | ((uint32_t)(uint8_t)s_q[b + 3] << 8)
                    | ((uint32_t)(uint8_t)s_q[b + 5] << 16)
                    | ((uint32_t)(uint8_t)s_q[b + 7] << 24);
        out_pairs[(size_t)g_out * 8 + tid] = make_int2((int)xe, (int)xo);
    }
}

extern "C" {

int oktin_q4_gemv_swiglu_q8_dp4a(
    const uint8_t* gate_w, const void* gate_s,
    const uint8_t* up_w, const void* up_s,
    const void* d_x_pairs, const float* d_x_scales, const float* d_x_bias,
    void* d_out_pairs, float* d_out_scales, float* d_out_bias,
    int inter_dim, int in_dim
) {
    if (inter_dim <= 0 || in_dim == 0) return 0;
    if (in_dim < 0 || (in_dim & 63) != 0 || (inter_dim & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if ((((uintptr_t)d_x_pairs) & 15u) != 0u
        || (((uintptr_t)d_out_pairs) & 15u) != 0u
        || ((((uintptr_t)gate_w) | ((uintptr_t)up_w)) & 7u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    int blocks = inter_dim >> 6;
    bool w_aligned16 = ((((uintptr_t)gate_w) | ((uintptr_t)up_w)) & 15u) == 0u;
    if (oktin_device_has_dp4a() && w_aligned16 && oktin_q4_use_u128(in_dim)) {
        kernel_q4_gemv_swiglu_q8_dp4a_impl<true><<<blocks, 256, 0, decode_stream()>>>(
            gate_w, (const __nv_bfloat16*)gate_s,
            up_w, (const __nv_bfloat16*)up_s,
            (const int2*)d_x_pairs, d_x_scales, d_x_bias,
            (int2*)d_out_pairs, d_out_scales, d_out_bias,
            inter_dim, in_dim
        );
    } else {
        kernel_q4_gemv_swiglu_q8_dp4a_impl<false><<<blocks, 256, 0, decode_stream()>>>(
            gate_w, (const __nv_bfloat16*)gate_s,
            up_w, (const __nv_bfloat16*)up_s,
            (const int2*)d_x_pairs, d_x_scales, d_x_bias,
            (int2*)d_out_pairs, d_out_scales, d_out_bias,
            inter_dim, in_dim
        );
    }
    return (int)cudaGetLastError();
}

// 17. residual_add_rmsnorm: fused hidden[i] += proj[i] (if proj != nullptr) + RMSNorm into out[i]
__global__ void kernel_residual_add_rmsnorm(
    float* __restrict__ hidden,
    const float* __restrict__ proj, // nullable
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out,
    int dim,
    float eps
) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int row = blockIdx.x;
    float* row_h = hidden + (size_t)row * dim;
    const float* row_p = proj ? (proj + (size_t)row * dim) : nullptr;
    float* row_out = out + (size_t)row * dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = row_p ? (row_h[i] + row_p[i]) : row_h[i];
        if (row_p) row_h[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    // Warp-level reduce then shared reduce
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sdata[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < (blockDim.x >> 5)) ? sdata[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, off);
        }
        if (lane == 0) sdata[0] = rsqrtf((total / (float)dim) + eps);
    }
    __syncthreads();

    float inv_rms = sdata[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        row_out[i] = row_h[i] * inv_rms * oktin_bf16_to_f32(weight[i]);
    }
}

int oktin_residual_add_rmsnorm(
    float* d_hidden,
    const float* d_proj,
    const void* d_weight_bf16,
    float* d_out,
    int rows,
    int hidden,
    float eps
) {
    int threads = 256;
    while (threads > hidden && threads > 32) threads >>= 1;
    kernel_residual_add_rmsnorm<<<rows, threads, 32 * sizeof(float), decode_stream()>>>(
        d_hidden, d_proj, (const __nv_bfloat16*)d_weight_bf16, d_out, hidden, eps
    );
    return (int)cudaGetLastError();
}

// 17b. residual_add_rmsnorm_q8: fused hidden += proj + RMSNorm + Q8_G64 quantize in ONE kernel!
// Eliminates global write/read of d_normed and cuts 57-73 kernel launches per token.
__global__ void kernel_residual_add_rmsnorm_q8(
    float* __restrict__ hidden,
    const float* __restrict__ proj, // nullable
    const __nv_bfloat16* __restrict__ weight,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int dim,
    float eps
) {
    extern __shared__ float smem[]; // [32] warp scratch + [dim] normed values
    float* s_warp = smem;
    float* s_normed = smem + 32;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = proj ? (hidden[i] + proj[i]) : hidden[i];
        if (proj) hidden[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < num_warps) ? s_warp[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, off);
        }
        if (lane == 0) s_warp[0] = rsqrtf((total / (float)dim) + eps);
    }
    __syncthreads();

    float inv_rms = s_warp[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        s_normed[i] = hidden[i] * inv_rms * oktin_bf16_to_f32(weight[i]);
    }
    __syncthreads();

    int n_groups = dim >> 6;
    for (int g = wid; g < n_groups; g += num_warps) {
        int base = g * 64;
        float v0 = s_normed[base + lane * 2];
        float v1 = s_normed[base + lane * 2 + 1];
        float a = fmaxf(fabsf(v0), fabsf(v1));
        for (int off = 16; off > 0; off >>= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        }
        float scale = a * (1.0f / 127.0f);
        float inv_scale = (a > 0.0f) ? (127.0f / a) : 0.0f;
        int q0 = __float2int_rn(v0 * inv_scale);
        int q1 = __float2int_rn(v1 * inv_scale);
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;

        int qsum = q0 + q1;
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffff, qsum, off);
        }
        if (lane == 0) {
            out_scales[g] = scale;
            out_bias[g] = -8.0f * (float)qsum * scale;
        }
        // Gather 4 consecutive lanes into 1 int2 (4 even bytes in .x, 4 odd bytes in .y)
        uint32_t e0 = (uint32_t)(uint8_t)(int8_t)q0;
        uint32_t o0 = (uint32_t)(uint8_t)(int8_t)q1;
        uint32_t e1 = __shfl_down_sync(0xffffffff, e0, 1);
        uint32_t e2 = __shfl_down_sync(0xffffffff, e0, 2);
        uint32_t e3 = __shfl_down_sync(0xffffffff, e0, 3);
        uint32_t o1 = __shfl_down_sync(0xffffffff, o0, 1);
        uint32_t o2 = __shfl_down_sync(0xffffffff, o0, 2);
        uint32_t o3 = __shfl_down_sync(0xffffffff, o0, 3);
        if ((lane & 3) == 0) {
            uint32_t xe = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
            uint32_t xo = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            out_pairs[(size_t)g * 8 + (lane >> 2)] = make_int2((int)xe, (int)xo);
        }
    }
}

static constexpr int MAX_TRACKED_CUDA_DEVS = 64;
static std::atomic<size_t> g_rmsnorm_q8_smem_configured[MAX_TRACKED_CUDA_DEVS];

int oktin_prepare_residual_rmsnorm_q8_smem(int hidden) {
    if (hidden <= 0 || (hidden & 63) != 0) return -1;
    size_t smem_bytes = (size_t)(32 + hidden) * sizeof(float);
    if (smem_bytes <= 48 * 1024) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    if (dev >= 0 && dev < MAX_TRACKED_CUDA_DEVS) {
        size_t configured = g_rmsnorm_q8_smem_configured[dev].load(std::memory_order_acquire);
        if (smem_bytes <= configured) return 0;
    }
    cudaError_t attr_rc = cudaFuncSetAttribute(
        kernel_residual_add_rmsnorm_q8,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)smem_bytes
    );
    if (attr_rc != cudaSuccess) {
        cudaGetLastError();
        return (int)attr_rc;
    }
    if (dev >= 0 && dev < MAX_TRACKED_CUDA_DEVS) {
        size_t prev = g_rmsnorm_q8_smem_configured[dev].load(std::memory_order_relaxed);
        while (prev < smem_bytes
               && !g_rmsnorm_q8_smem_configured[dev].compare_exchange_weak(
                   prev, smem_bytes, std::memory_order_release, std::memory_order_relaxed)) {}
    }
    return 0;
}

int oktin_residual_add_rmsnorm_q8(
    float* d_hidden,
    const float* d_proj,
    const void* d_weight_bf16,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int hidden,
    float eps
) {
    if (hidden <= 0 || (hidden & 63) != 0) return -1;
    size_t smem_bytes = (size_t)(32 + hidden) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        int dev = 0;
        bool already_ok = false;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < MAX_TRACKED_CUDA_DEVS) {
            already_ok = smem_bytes <= g_rmsnorm_q8_smem_configured[dev].load(std::memory_order_acquire);
        } else {
            cudaGetLastError();
        }
        if (!already_ok && oktin_prepare_residual_rmsnorm_q8_smem(hidden) != 0) {
            // Device cannot opt in to required dynamic SMEM: fall back to unfused path outside capture.
            float* d_tmp = nullptr;
            cudaError_t mr = cudaMalloc(&d_tmp, (size_t)hidden * sizeof(float));
            if (mr != cudaSuccess) return (int)mr;
            int rc = oktin_residual_add_rmsnorm(d_hidden, d_proj, d_weight_bf16, d_tmp, 1, hidden, eps);
            if (rc == 0) {
                rc = oktin_quantize_q8_g64(d_tmp, d_out_pairs, d_out_scales, d_out_bias, hidden);
            }
            cudaFree(d_tmp);
            return rc;
        }
    }
    kernel_residual_add_rmsnorm_q8<<<1, 256, smem_bytes, decode_stream()>>>(
        d_hidden, d_proj, (const __nv_bfloat16*)d_weight_bf16,
        (int2*)d_out_pairs, d_out_scales, d_out_bias, hidden, eps
    );
    return (int)cudaGetLastError();
}

// Fused per-head RMSNorm on a disjoint (i0, i1) element pair before RoPE rotation.
// Requires blockDim.x == head_dim / 2 and half <= 256 (s_buf has 8 warp slots).
__device__ __forceinline__ void oktin_head_rmsnorm_pair(
    float& x0,
    float& x1,
    int i0,
    int i1,
    const __nv_bfloat16* __restrict__ w,
    float eps,
    float s_buf[8],
    int idx,
    int head_dim
) {
    if (w == nullptr) return;
    int half = head_dim >> 1;
    int lane = idx & 31;
    int wid = idx >> 5;
    int n_warps = (half + 31) >> 5;
    int active_lanes = min(32, half - wid * 32);
    float ss = x0 * x0 + x1 * x1;
    if (active_lanes == 32) {
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffffu, ss, off);
        }
    } else {
        unsigned mask = (1u << active_lanes) - 1u;
        for (int off = 16; off > 0; off >>= 1) {
            int src = lane ^ off;
            float other = __shfl_sync(mask, ss, (src < active_lanes) ? src : lane);
            if (src < active_lanes) ss += other;
        }
    }
    if (lane == 0) s_buf[wid] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int ww = 0; ww < n_warps; ++ww) {
        total += s_buf[ww];
    }
    float inv_rms = rsqrtf(total / (float)head_dim + eps);
    x0 = x0 * inv_rms * oktin_bf16_to_f32(__ldg(&w[i0]));
    x1 = x1 * inv_rms * oktin_bf16_to_f32(__ldg(&w[i1]));
}

// 18. rope_kv_append_g: fused RoPE(Q) + RoPE(K) + KV_append(K, V) + optional Q/K RMSNorm!
__global__ void kernel_rope_kv_append_g(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const float* __restrict__ inv_freq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float rms_eps
) {
    __shared__ float s_norm[8];
    int b = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = d_params[1];
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        float* qh = q + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)kh * head_dim;
        const float* vp = v + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache[base + i0] = oktin_f32_to_bf16(r0);
        k_cache[base + i1] = oktin_f32_to_bf16(r1);
        v_cache[base + i0] = oktin_f32_to_bf16(vp[i0]);
        v_cache[base + i1] = oktin_f32_to_bf16(vp[i1]);
    }
}

int oktin_rope_kv_append_g(
    float* d_q, float* d_k, const float* d_v,
    void* d_k_cache_bf16, void* d_v_cache_bf16,
    const float* d_inv_freq,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    const int* d_params,
    const void* d_q_norm_w,
    const void* d_k_norm_w,
    float rms_eps
) {
    int half = head_dim >> 1;
    if (half <= 0) return 0;
    if (half > 256 && (d_q_norm_w != nullptr || d_k_norm_w != nullptr)) return -1;
    kernel_rope_kv_append_g<<<num_heads + num_kv_heads, half, 0, decode_stream()>>>(
        d_q, d_k, d_v,
        (__nv_bfloat16*)d_k_cache_bf16,
        (__nv_bfloat16*)d_v_cache_bf16,
        d_inv_freq,
        num_heads, num_kv_heads, head_dim, rotary_dim, d_params,
        (const __nv_bfloat16*)d_q_norm_w,
        (const __nv_bfloat16*)d_k_norm_w,
        rms_eps
    );
    return (int)cudaGetLastError();
}

// 19. argmax_fast: 2-stage 64-block parallel argmax over vocab logits (20x faster than 1-block!)
__global__ void kernel_argmax_stage1(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float best_v = -1e38f;
    uint32_t best_i = 0;

    int n4 = (((uintptr_t)logits & 15) == 0) ? (n >> 2) : 0;
    const float4* logits4 = (const float4*)logits;
    for (int i4 = blockIdx.x * blockDim.x + tid; i4 < n4; i4 += stride) {
        float4 v4 = __ldg(&logits4[i4]);
        int base = i4 << 2;
        if (v4.x > best_v) { best_v = v4.x; best_i = (uint32_t)base; }
        if (v4.y > best_v) { best_v = v4.y; best_i = (uint32_t)(base + 1); }
        if (v4.z > best_v) { best_v = v4.z; best_i = (uint32_t)(base + 2); }
        if (v4.w > best_v) { best_v = v4.w; best_i = (uint32_t)(base + 3); }
    }
    for (int i = (n4 << 2) + blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = __ldg(&logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = (uint32_t)i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) {
        s_val[warp_id] = best_v;
        s_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
        int num_warps = blockDim.x >> 5;
        float wv = (lane < num_warps) ? s_val[lane] : -1e38f;
        uint32_t wi = (lane < num_warps) ? s_idx[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, wv, off);
            uint32_t oi = __shfl_down_sync(0xffffffff, wi, off);
            if (ov > wv) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

__global__ void kernel_argmax_stage2(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    int num_blocks,
    uint32_t* __restrict__ out_idx
) {
    __shared__ float s_val[64];
    __shared__ uint32_t s_idx[64];
    int tid = threadIdx.x;
    s_val[tid] = (tid < num_blocks) ? block_vals[tid] : -1e38f;
    s_idx[tid] = (tid < num_blocks) ? block_idxs[tid] : 0;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = s_idx[0];
}

int oktin_argmax_fast(
    const float* d_logits,
    int n,
    float* d_tmp_vals,
    uint32_t* d_tmp_idxs,
    uint32_t* d_out_idx
) {
    constexpr int NUM_BLOCKS = 64;
    kernel_argmax_stage1<<<NUM_BLOCKS, 256, 0, decode_stream()>>>(
        d_logits, n, d_tmp_vals, d_tmp_idxs
    );
    kernel_argmax_stage2<<<1, 64, 0, decode_stream()>>>(
        d_tmp_vals, d_tmp_idxs, NUM_BLOCKS, d_out_idx
    );
    return (int)cudaGetLastError();
}

// 19b. gumbel_argmax_f32: fused stateless SplitMix64 Gumbel-Max sampling over vocab logits.
// Reuses the 2-stage 64-block reduction buffers (`d_tmp_vals`/`d_tmp_idxs`) with zero extra VRAM.
__device__ __forceinline__ float oktin_gumbel_noise(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + (uint64_t)idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Map top 24 bits to uniform [0, 1) and clamp strictly inside (1e-7, 1 - 1e-7)
    // so both logf(u) and logf(-logf(u)) stay finite.
    float u = (float)((uint32_t)(z >> 40)) * (1.0f / 16777216.0f);
    u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
    return -logf(-logf(u));
}

__global__ void kernel_gumbel_argmax_stage1(
    const float* __restrict__ logits,
    int n,
    float inv_temp,
    uint64_t seed,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float best_v = -INFINITY;
    uint32_t best_i = 0;

    int n4 = (((uintptr_t)logits & 15) == 0) ? (n >> 2) : 0;
    const float4* logits4 = (const float4*)logits;
    for (int i4 = blockIdx.x * blockDim.x + tid; i4 < n4; i4 += stride) {
        float4 v4 = __ldg(&logits4[i4]);
        int base = i4 << 2;
        if (isfinite(v4.x)) {
            float s = v4.x * inv_temp + oktin_gumbel_noise(seed, (uint32_t)base);
            if (s > best_v) { best_v = s; best_i = (uint32_t)base; }
        }
        if (isfinite(v4.y)) {
            float s = v4.y * inv_temp + oktin_gumbel_noise(seed, (uint32_t)(base + 1));
            if (s > best_v) { best_v = s; best_i = (uint32_t)(base + 1); }
        }
        if (isfinite(v4.z)) {
            float s = v4.z * inv_temp + oktin_gumbel_noise(seed, (uint32_t)(base + 2));
            if (s > best_v) { best_v = s; best_i = (uint32_t)(base + 2); }
        }
        if (isfinite(v4.w)) {
            float s = v4.w * inv_temp + oktin_gumbel_noise(seed, (uint32_t)(base + 3));
            if (s > best_v) { best_v = s; best_i = (uint32_t)(base + 3); }
        }
    }
    for (int i = (n4 << 2) + blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        float v = __ldg(&logits[i]);
        if (isfinite(v)) {
            float s = v * inv_temp + oktin_gumbel_noise(seed, (uint32_t)i);
            if (s > best_v) {
                best_v = s;
                best_i = (uint32_t)i;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) {
        s_val[warp_id] = best_v;
        s_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (warp_id == 0) {
        int num_warps = blockDim.x >> 5;
        float wv = (lane < num_warps) ? s_val[lane] : -INFINITY;
        uint32_t wi = (lane < num_warps) ? s_idx[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, wv, off);
            uint32_t oi = __shfl_down_sync(0xffffffff, wi, off);
            if (ov > wv) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

int oktin_gumbel_argmax_f32(
    const float* d_logits,
    int n,
    float temperature,
    uint64_t seed,
    float* d_tmp_vals,
    uint32_t* d_tmp_idxs,
    uint32_t* d_out_idx
) {
    if (!d_logits || !d_tmp_vals || !d_tmp_idxs || !d_out_idx ||
        n <= 0 || !isfinite(temperature) || temperature <= 0.0f) {
        return (int)cudaErrorInvalidValue;
    }
    constexpr int NUM_BLOCKS = 64;
    float inv_temp = 1.0f / temperature;
    if (!isfinite(inv_temp)) {
        return (int)cudaErrorInvalidValue;
    }
    kernel_gumbel_argmax_stage1<<<NUM_BLOCKS, 256, 0, decode_stream()>>>(
        d_logits, n, inv_temp, seed, d_tmp_vals, d_tmp_idxs
    );
    kernel_argmax_stage2<<<1, 64, 0, decode_stream()>>>(
        d_tmp_vals, d_tmp_idxs, NUM_BLOCKS, d_out_idx
    );
    return (int)cudaGetLastError();
}

// 20. Batched GPU Prefill Kernels (M > 1 prompt tokens in parallel!)
__global__ void kernel_embed_lookup_q4_batch(
    const uint8_t* __restrict__ table_q4,
    const __nv_bfloat16* __restrict__ scales_bf16,
    const uint32_t* __restrict__ tokens,
    int batch_m,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= batch_m || i >= hidden) return;
    int tid = (int)(tokens[m] % (uint32_t)vocab);
    int packed_per_row = hidden >> 1;
    int groups_per_row = hidden >> 6;
    uint8_t byte = table_q4[(size_t)tid * packed_per_row + (i >> 1)];
    int q = (i & 1) ? (((byte >> 4) & 0x0F) - 8) : ((byte & 0x0F) - 8);
    float s = oktin_bf16_to_f32(scales_bf16[(size_t)tid * groups_per_row + (i >> 6)]);
    out[(size_t)m * hidden + i] = (float)q * s;
}

int oktin_embed_lookup_q4_batch(
    const uint8_t* d_table_q4, const void* d_scales_bf16,
    const uint32_t* d_tokens, int batch_m, int vocab, int hidden, float* d_out
) {
    dim3 grid((hidden + 255) / 256, batch_m);
    kernel_embed_lookup_q4_batch<<<grid, 256, 0, decode_stream()>>>(
        d_table_q4, (const __nv_bfloat16*)d_scales_bf16, d_tokens, batch_m, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_embed_lookup_bf16_batch(
    const __nv_bfloat16* __restrict__ table,
    const uint32_t* __restrict__ tokens,
    int batch_m,
    int vocab,
    int hidden,
    float* __restrict__ out
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= batch_m || i >= hidden) return;
    int tid = (int)(tokens[m] % (uint32_t)vocab);
    out[(size_t)m * hidden + i] = oktin_bf16_to_f32(table[(size_t)tid * hidden + i]);
}

int oktin_embed_lookup_bf16_batch(
    const void* d_table_bf16, const uint32_t* d_tokens,
    int batch_m, int vocab, int hidden, float* d_out
) {
    dim3 grid((hidden + 255) / 256, batch_m);
    kernel_embed_lookup_bf16_batch<<<grid, 256, 0, decode_stream()>>>(
        (const __nv_bfloat16*)d_table_bf16, d_tokens, batch_m, vocab, hidden, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_add_bf16_bias_batch(
    float* __restrict__ dst,
    const __nv_bfloat16* __restrict__ bias,
    int batch_m,
    int dim
) {
    int m = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < batch_m && i < dim) {
        dst[(size_t)m * dim + i] += oktin_bf16_to_f32(__ldg(&bias[i]));
    }
}

int oktin_add_bf16_bias_batch(float* d_dst, const void* d_bias_bf16, int batch_m, int dim) {
    dim3 grid((dim + 255) / 256, batch_m);
    kernel_add_bf16_bias_batch<<<grid, 256, 0, decode_stream()>>>(
        d_dst, (const __nv_bfloat16*)d_bias_bf16, batch_m, dim
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_visual_merge(float* hidden, const float* image, int count, int add) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) hidden[i] = add ? hidden[i] + image[i] : image[i];
}

int oktin_visual_merge(float* hidden, const float* image, int count, int add) {
    kernel_visual_merge<<<(count+255)/256, 256, 0, decode_stream()>>>(hidden, image, count, add);
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_kv_append_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const float* __restrict__ inv_freq,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float rms_eps, int image_start, int gh, int gw
) {
    __shared__ float s_norm[8];
    int b = blockIdx.x;
    int m = blockIdx.y;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (m >= batch_m || idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = start_pos + m;
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        // Shift the whole sequence by image_len - max(grid) so normal
        // autoregressive decode positions need no per-image state.
        int coord = pos;
        if (gh > 0 && pos < image_start + gh * gw) {
            coord += gh * gw - max(gh, gw);
            if (pos >= image_start) {
                int patch = pos - image_start;
                coord -= patch;
                if (idx < 60 && idx % 3 == 1) coord += patch / gw;
                if (idx < 60 && idx % 3 == 2) coord += patch % gw;
            }
        }
        float angle = (float)coord * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        int q_dim = num_heads * head_dim;
        float* qh = q + (size_t)m * q_dim + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)m * kv_dim + (size_t)kh * head_dim;
        const float* vp = v + (size_t)m * kv_dim + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache[base + i0] = oktin_f32_to_bf16(r0);
        k_cache[base + i1] = oktin_f32_to_bf16(r1);
        v_cache[base + i0] = oktin_f32_to_bf16(vp[i0]);
        v_cache[base + i1] = oktin_f32_to_bf16(vp[i1]);
    }
}

int oktin_rope_kv_append_batch(
    float* d_q, float* d_k, const float* d_v,
    void* d_k_cache_bf16, void* d_v_cache_bf16,
    const float* d_inv_freq,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    const void* d_q_norm_w, const void* d_k_norm_w, float rms_eps, int image_start, int gh, int gw
) {
    int half = head_dim >> 1;
    if (half <= 0 || batch_m <= 0) return 0;
    if (half > 256 && (d_q_norm_w != nullptr || d_k_norm_w != nullptr)) return -1;
    dim3 grid(num_heads + num_kv_heads, batch_m);
    kernel_rope_kv_append_batch<<<grid, half, 0, decode_stream()>>>(
        d_q, d_k, d_v,
        (__nv_bfloat16*)d_k_cache_bf16,
        (__nv_bfloat16*)d_v_cache_bf16,
        d_inv_freq, batch_m, start_pos, num_heads, num_kv_heads, head_dim, rotary_dim,
        (const __nv_bfloat16*)d_q_norm_w,
        (const __nv_bfloat16*)d_k_norm_w,
        rms_eps, image_start, gh, gw
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_bf16_batch(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const __nv_bfloat16* k_head = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const __nv_bfloat16* v_head = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], oktin_bf16_to_f32(__ldg(&k_head[lane + i * 32])), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * scale;

        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);

        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(__ldg(&v_head[lane + i * 32])), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];

    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) {
                g_max = s_max[w];
            }
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_bf16_batch(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (head_dim <= 0 || head_dim > 256) return -1;
    dim3 grid(num_heads, batch_m);
    kernel_gqa_attention_kv_bf16_batch<<<grid, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
    );
    return (int)cudaGetLastError();
}

// =============================================================================
// Phase 2.2: Per-head Q8 KV Cache kernels (~48-50% VRAM reduction vs BF16)
// =============================================================================

__device__ __forceinline__ float block_reduce_max_abs_kv(float v, float* s_buf, int tid, int half_dim) {
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (half_dim + 31) >> 5;
    int active_lanes = min(32, half_dim - wid * 32);
    if (active_lanes == 32) {
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
    } else {
        unsigned mask = (1u << active_lanes) - 1u;
        for (int off = 16; off > 0; off >>= 1) {
            int src = lane ^ off;
            float other = __shfl_sync(mask, v, (src < active_lanes) ? src : lane);
            if (src < active_lanes) v = fmaxf(v, other);
        }
    }
    if (lane == 0) s_buf[wid] = v;
    __syncthreads();
    float m = 0.0f;
    for (int w = 0; w < n_warps; ++w) {
        m = fmaxf(m, s_buf[w]);
    }
    return m;
}

__global__ void kernel_rope_kv_append_q8_g(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    int8_t* __restrict__ v_cache_q8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float rms_eps
) {
    __shared__ float s_norm[8];
    int pos = d_params[1];
    int b = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        float* qh = q + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)kh * head_dim;
        const float* vp = v + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[i0];
        float v1 = vp[i1];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 127.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (127.0f / vm) : 0.0f;

        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));
        v_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(v0 * ivs)));
        v_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * ivs)));
        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_q8_g(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, int8_t* d_v_cache_q8,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim, const int* d_params,
    const void* d_q_norm_w, const void* d_k_norm_w, float rms_eps
) {
    int half = head_dim >> 1;
    if (half <= 0 || half > 256) return -1;
    kernel_rope_kv_append_q8_g<<<num_heads + num_kv_heads, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
        d_inv_freq, num_heads, num_kv_heads, head_dim, rotary_dim, d_params,
        (const __nv_bfloat16*)d_q_norm_w, (const __nv_bfloat16*)d_k_norm_w, rms_eps
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_kv_append_q8_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    int8_t* __restrict__ v_cache_q8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float rms_eps
) {
    __shared__ float s_norm[8];
    int b = blockIdx.x;
    int m = blockIdx.y;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (m >= batch_m || idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = start_pos + m;
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        int q_dim = num_heads * head_dim;
        float* qh = q + (size_t)m * q_dim + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        float* kp = k + (size_t)m * kv_dim + (size_t)kh * head_dim;
        const float* vp = v + (size_t)m * kv_dim + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[i0];
        float v1 = vp[i1];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 127.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (127.0f / vm) : 0.0f;

        size_t base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));
        v_cache_q8[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(v0 * ivs)));
        v_cache_q8[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * ivs)));
        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_q8_batch(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, int8_t* d_v_cache_q8,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    const void* d_q_norm_w, const void* d_k_norm_w, float rms_eps
) {
    int half = head_dim >> 1;
    if (batch_m <= 0) return 0;
    if (half <= 0 || half > 256) return -1;
    dim3 grid(num_heads + num_kv_heads, batch_m);
    kernel_rope_kv_append_q8_batch<<<grid, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
        d_inv_freq, batch_m, start_pos, num_heads, num_kv_heads, head_dim, rotary_dim,
        (const __nv_bfloat16*)d_q_norm_w, (const __nv_bfloat16*)d_k_norm_w, rms_eps
    );
    return (int)cudaGetLastError();
}

} // extern "C"

template <bool FUSE_Q8, bool IS_K8V4>
__global__ void kernel_gqa_attention_kv_hd128_g_impl(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int num_heads,
    int num_kv_heads,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    float scale
) {
    constexpr int NUM_WARPS = 8;
    int h = blockIdx.x;
    if (h >= num_heads) return;
    int seq_len = d_params[2];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * 128;
    const float* q_head = q + (size_t)h * 128;

    float4 qv = __ldg(&((const float4*)q_head)[lane]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max_w = -1e30f;
    float sum_w = 0.0f;
    [[maybe_unused]] float sum_wv = 0.0f;
    [[maybe_unused]] int v_shift = (lane >> 4) << 2;
    [[maybe_unused]] int v_lane = lane & 15;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * 128;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);
        char4 k4 = __ldg(&((const char4*)k_head)[lane]);
        float dot = fmaf(qv.x, (float)k4.x, 0.0f);
        dot = fmaf(qv.y, (float)k4.y, dot);
        dot = fmaf(qv.z, (float)k4.z, dot);
        dot = fmaf(qv.w, (float)k4.w, dot);
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        // Factor ks out of the dot loop (minor FP32 reassociation vs per-element k * ks).
        float score = dot * (ks * scale);
        float exp_cur;
        if (score > max_w) {
            float exp_old = (sum_w > 0.0f) ? exp2f((max_w - score) * 1.4426950408889634f) : 0.0f;
            a0 *= exp_old; a1 *= exp_old; a2 *= exp_old; a3 *= exp_old;
            if constexpr (IS_K8V4) sum_wv *= exp_old;
            sum_w *= exp_old;
            max_w = score;
            exp_cur = 1.0f;
        } else {
            exp_cur = exp2f((score - max_w) * 1.4426950408889634f);
        }
        float ev = exp_cur * vs;
        if constexpr (IS_K8V4) {
            int v_stride = num_kv_heads * 64;
            const uint8_t* v_head = ((const uint8_t*)v_cache) + (size_t)t * v_stride + (size_t)kv_h * 64;
            uint32_t pk = __ldg(&((const uint32_t*)v_head)[v_lane]) >> v_shift;
            a0 = fmaf(ev, (float)(pk & 0x0Fu), a0);
            a1 = fmaf(ev, (float)((pk >> 8) & 0x0Fu), a1);
            a2 = fmaf(ev, (float)((pk >> 16) & 0x0Fu), a2);
            a3 = fmaf(ev, (float)((pk >> 24) & 0x0Fu), a3);
            sum_wv += ev;
        } else {
            const int8_t* v_head = ((const int8_t*)v_cache) + (size_t)t * kv_stride + (size_t)kv_h * 128;
            char4 v4 = __ldg(&((const char4*)v_head)[lane]);
            a0 = fmaf(ev, (float)v4.x, a0);
            a1 = fmaf(ev, (float)v4.y, a1);
            a2 = fmaf(ev, (float)v4.z, a2);
            a3 = fmaf(ev, (float)v4.w, a3);
        }
        sum_w += exp_cur;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    [[maybe_unused]] __shared__ float s_sum_wv[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][128];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
        if constexpr (IS_K8V4) {
            s_sum_wv[warp_id] = sum_wv;
        }
    }
    int base_d = lane << 2;
    s_acc[warp_id][base_d] = a0;
    s_acc[warp_id][base_d + 1] = a1;
    s_acc[warp_id][base_d + 2] = a2;
    s_acc[warp_id][base_d + 3] = a3;
    __syncthreads();

    float out_val = 0.0f;
    if (tid < 128) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        [[maybe_unused]] float g_sum_wv = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                if constexpr (IS_K8V4) {
                    g_sum_wv += s_sum_wv[w] * alpha;
                }
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        if constexpr (IS_K8V4) {
            out_val = (g_sum > 0.0f) ? ((g_acc - 8.0f * g_sum_wv) / g_sum) : 0.0f;
        } else {
            out_val = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
        }
        if constexpr (!FUSE_Q8) {
            out[(size_t)h * 128 + tid] = out_val;
        }
    }
    if constexpr (FUSE_Q8) {
        oktin_attn_pack_q8_g64(
            out_val, s_acc[0], out_pairs, out_scales, out_bias, h, tid, warp_id, lane, 128
        );
    }
}

template <bool FUSE_Q8>
__global__ void kernel_gqa_attention_kv_quant_generic_impl(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    float scale,
    int is_k8v4
);

// For head_dim == 128, row/head strides are multiples of 512 B (q), 128 B (k/v q8), and 64 B (v q4),
// so base-pointer alignment guarantees aligned float4/char4/uchar4 loads for every head and token.
static inline bool oktin_hd128_vec_aligned(const float* d_q, const int8_t* d_k, const void* d_v) {
    return d_q != nullptr && d_k != nullptr && d_v != nullptr &&
           (((uintptr_t)d_q & 15u) == 0) &&
           (((uintptr_t)d_k & 3u) == 0) &&
           (((uintptr_t)d_v & 3u) == 0);
}

static inline bool oktin_valid_gqa_args(int num_heads, int num_kv_heads, const int* d_params) {
    return num_heads > 0 && num_kv_heads > 0 && (num_heads % num_kv_heads) == 0 && d_params != nullptr;
}

extern "C" {

int oktin_gqa_attention_kv_q8_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale
) {
    if (head_dim <= 0 || head_dim > 256 || !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params)) return -1;
    if (head_dim == 128 && oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q8)) {
        kernel_gqa_attention_kv_hd128_g_impl<false, false><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_out, nullptr, nullptr, nullptr,
            num_heads, num_kv_heads, d_params, scale
        );
    } else {
        kernel_gqa_attention_kv_quant_generic_impl<false><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_out, nullptr, nullptr, nullptr,
            num_heads, num_kv_heads, head_dim, d_params, scale, 0
        );
    }
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv_q8_q8_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale
) {
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 63) != 0 || !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params)) return -1;
    if (head_dim == 128 && oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q8)) {
        kernel_gqa_attention_kv_hd128_g_impl<true, false><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias,
            num_heads, num_kv_heads, d_params, scale
        );
    } else {
        kernel_gqa_attention_kv_quant_generic_impl<true><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias,
            num_heads, num_kv_heads, head_dim, d_params, scale, 0
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

template <bool IS_K8V4>
__global__ void kernel_gqa_attention_kv_hd128_batch_impl(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * 128;
    int kv_stride = num_kv_heads * 128;
    const float* q_head = q + (size_t)m * q_dim + (size_t)h * 128;

    float4 qv = __ldg(&((const float4*)q_head)[lane]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max_w = -1e30f;
    float sum_w = 0.0f;
    [[maybe_unused]] float sum_wv = 0.0f;
    [[maybe_unused]] int v_shift = (lane >> 4) << 2;
    [[maybe_unused]] int v_lane = lane & 15;

    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * 128;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);
        char4 k4 = __ldg(&((const char4*)k_head)[lane]);
        float dot = fmaf(qv.x, (float)k4.x, 0.0f);
        dot = fmaf(qv.y, (float)k4.y, dot);
        dot = fmaf(qv.z, (float)k4.z, dot);
        dot = fmaf(qv.w, (float)k4.w, dot);
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * (ks * scale);
        float exp_cur;
        if (score > max_w) {
            float exp_old = (sum_w > 0.0f) ? exp2f((max_w - score) * 1.4426950408889634f) : 0.0f;
            a0 *= exp_old; a1 *= exp_old; a2 *= exp_old; a3 *= exp_old;
            if constexpr (IS_K8V4) sum_wv *= exp_old;
            sum_w *= exp_old;
            max_w = score;
            exp_cur = 1.0f;
        } else {
            exp_cur = exp2f((score - max_w) * 1.4426950408889634f);
        }
        float ev = exp_cur * vs;
        if constexpr (IS_K8V4) {
            int v_stride = num_kv_heads * 64;
            const uint8_t* v_head = ((const uint8_t*)v_cache) + (size_t)t * v_stride + (size_t)kv_h * 64;
            uint32_t pk = __ldg(&((const uint32_t*)v_head)[v_lane]) >> v_shift;
            a0 = fmaf(ev, (float)(pk & 0x0Fu), a0);
            a1 = fmaf(ev, (float)((pk >> 8) & 0x0Fu), a1);
            a2 = fmaf(ev, (float)((pk >> 16) & 0x0Fu), a2);
            a3 = fmaf(ev, (float)((pk >> 24) & 0x0Fu), a3);
            sum_wv += ev;
        } else {
            const int8_t* v_head = ((const int8_t*)v_cache) + (size_t)t * kv_stride + (size_t)kv_h * 128;
            char4 v4 = __ldg(&((const char4*)v_head)[lane]);
            a0 = fmaf(ev, (float)v4.x, a0);
            a1 = fmaf(ev, (float)v4.y, a1);
            a2 = fmaf(ev, (float)v4.z, a2);
            a3 = fmaf(ev, (float)v4.w, a3);
        }
        sum_w += exp_cur;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    [[maybe_unused]] __shared__ float s_sum_wv[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][128];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
        if constexpr (IS_K8V4) {
            s_sum_wv[warp_id] = sum_wv;
        }
    }
    int base_d = lane << 2;
    s_acc[warp_id][base_d] = a0;
    s_acc[warp_id][base_d + 1] = a1;
    s_acc[warp_id][base_d + 2] = a2;
    s_acc[warp_id][base_d + 3] = a3;
    __syncthreads();

    if (tid < 128) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        [[maybe_unused]] float g_sum_wv = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                if constexpr (IS_K8V4) {
                    g_sum_wv += s_sum_wv[w] * alpha;
                }
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        float out_val;
        if constexpr (IS_K8V4) {
            out_val = (g_sum > 0.0f) ? ((g_acc - 8.0f * g_sum_wv) / g_sum) : 0.0f;
        } else {
            out_val = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
        }
        out[(size_t)m * q_dim + (size_t)h * 128 + tid] = out_val;
    }
}

// Tiled shared-memory Q8 FlashAttention for head_dim == 128:
// Each block covers TILE_Q=8 consecutive query tokens (1 warp per token) and stages
// TILE_KV=32 K/V rows (int4 16B cooperative loads, 8.25 KiB smem) per iteration.
// When IS_GQA2 is true (num_heads == 2 * num_kv_heads), each KV tile feeds 2 query heads (16x reuse).
template <bool IS_GQA2>
__global__ void kernel_gqa_attention_kv_q8_flash_hd128_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale
) {
    constexpr int TILE_Q = 8;
    constexpr int TILE_KV = 32;
    int bx = blockIdx.x;
    int m_base = blockIdx.y * TILE_Q;
    if (m_base >= batch_m) return;
    if constexpr (IS_GQA2) {
        if (bx >= num_kv_heads) return;
    } else {
        if (bx >= num_heads) return;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int m = m_base + warp_id;
    bool q_valid = (m < batch_m);
    int seq_len = q_valid ? (start_pos + m + 1) : 0;
    int max_seq_in_tile = start_pos + min(batch_m, m_base + TILE_Q);
    int q_dim = num_heads * 128;
    int kv_stride = num_kv_heads * 128;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = IS_GQA2 ? bx : (bx / (kv_group > 0 ? kv_group : 1));
    int h0 = IS_GQA2 ? (bx * 2) : bx;
    [[maybe_unused]] int h1 = IS_GQA2 ? (h0 + 1) : bx;

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (q_valid) {
        q0 = __ldg(&((const float4*)(q + (size_t)m * q_dim + (size_t)h0 * 128))[lane]);
        if constexpr (IS_GQA2) {
            q1 = __ldg(&((const float4*)(q + (size_t)m * q_dim + (size_t)h1 * 128))[lane]);
        }
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max0 = -1e30f, sum0 = 0.0f;
    [[maybe_unused]] float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    [[maybe_unused]] float max1 = -1e30f, sum1 = 0.0f;

    __shared__ __align__(16) int8_t s_k[TILE_KV][128];
    __shared__ __align__(16) int8_t s_v[TILE_KV][128];
    __shared__ float s_ks[TILE_KV];
    __shared__ float s_vs[TILE_KV];

    for (int t0 = 0; t0 < max_seq_in_tile; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, max_seq_in_tile - t0);
        // 32 rows * 8 int4 (16B) = 256 int4 = exactly 1 int4 load per thread.
        int r_ld = tid >> 3;
        int c_ld = tid & 7;
        if (r_ld < tile_len) {
            const int4* kp = (const int4*)(k_cache_q8 + (size_t)(t0 + r_ld) * kv_stride + (size_t)kv_h * 128);
            const int4* vp = (const int4*)(v_cache_q8 + (size_t)(t0 + r_ld) * kv_stride + (size_t)kv_h * 128);
            ((int4*)s_k[r_ld])[c_ld] = __ldg(&kp[c_ld]);
            ((int4*)s_v[r_ld])[c_ld] = __ldg(&vp[c_ld]);
        }
        if (tid < tile_len) {
            size_t si = (size_t)(t0 + tid) * num_kv_heads + (size_t)kv_h;
            s_ks[tid] = __ldg(&k_scales[si]);
            s_vs[tid] = __ldg(&v_scales[si]);
        }
        __syncthreads();

        if (q_valid && t0 < seq_len) {
            int r_end = min(tile_len, seq_len - t0);
            for (int r = 0; r < r_end; ++r) {
                char4 k4 = ((const char4*)s_k[r])[lane];
                float kx = (float)k4.x, ky = (float)k4.y, kz = (float)k4.z, kw = (float)k4.w;
                float d0 = fmaf(q0.x, kx, fmaf(q0.y, ky, fmaf(q0.z, kz, q0.w * kw)));
                if constexpr (IS_GQA2) {
                    float d1 = fmaf(q1.x, kx, fmaf(q1.y, ky, fmaf(q1.z, kz, q1.w * kw)));
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffff, d0, off);
                        d1 += __shfl_xor_sync(0xffffffff, d1, off);
                    }
                    float ks_s = s_ks[r] * scale;
                    float vs = s_vs[r];
                    float s0 = d0 * ks_s, s1 = d1 * ks_s;
                    float nm0 = fmaxf(max0, s0), nm1 = fmaxf(max1, s1);
                    float eo0 = (sum0 > 0.0f) ? __expf(max0 - nm0) : 0.0f;
                    float eo1 = (sum1 > 0.0f) ? __expf(max1 - nm1) : 0.0f;
                    float ec0 = __expf(s0 - nm0), ec1 = __expf(s1 - nm1);
                    float ev0 = ec0 * vs, ev1 = ec1 * vs;
                    char4 v4 = ((const char4*)s_v[r])[lane];
                    float vx = (float)v4.x, vy = (float)v4.y, vz = (float)v4.z, vw = (float)v4.w;
                    a0 = fmaf(ev0, vx, a0 * eo0); a1 = fmaf(ev0, vy, a1 * eo0);
                    a2 = fmaf(ev0, vz, a2 * eo0); a3 = fmaf(ev0, vw, a3 * eo0);
                    b0 = fmaf(ev1, vx, b0 * eo1); b1 = fmaf(ev1, vy, b1 * eo1);
                    b2 = fmaf(ev1, vz, b2 * eo1); b3 = fmaf(ev1, vw, b3 * eo1);
                    sum0 = fmaf(sum0, eo0, ec0); max0 = nm0;
                    sum1 = fmaf(sum1, eo1, ec1); max1 = nm1;
                } else {
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffff, d0, off);
                    }
                    float s0 = d0 * (s_ks[r] * scale);
                    float nm0 = fmaxf(max0, s0);
                    float eo0 = (sum0 > 0.0f) ? __expf(max0 - nm0) : 0.0f;
                    float ec0 = __expf(s0 - nm0);
                    float ev0 = ec0 * s_vs[r];
                    char4 v4 = ((const char4*)s_v[r])[lane];
                    a0 = fmaf(ev0, (float)v4.x, a0 * eo0);
                    a1 = fmaf(ev0, (float)v4.y, a1 * eo0);
                    a2 = fmaf(ev0, (float)v4.z, a2 * eo0);
                    a3 = fmaf(ev0, (float)v4.w, a3 * eo0);
                    sum0 = fmaf(sum0, eo0, ec0);
                    max0 = nm0;
                }
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        float i0 = (sum0 > 0.0f) ? (1.0f / sum0) : 0.0f;
        ((float4*)(out + (size_t)m * q_dim + (size_t)h0 * 128))[lane] =
            make_float4(a0 * i0, a1 * i0, a2 * i0, a3 * i0);
        if constexpr (IS_GQA2) {
            float i1 = (sum1 > 0.0f) ? (1.0f / sum1) : 0.0f;
            ((float4*)(out + (size_t)m * q_dim + (size_t)h1 * 128))[lane] =
                make_float4(b0 * i1, b1 * i1, b2 * i1, b3 * i1);
        }
    }
}

extern "C" {

__global__ void kernel_gqa_attention_kv_q8_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const int8_t* v_head = v_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * (ks * scale);
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        for (int i = 0; i < n_items; ++i) {
            acc[i] = fmaf(exp_cur * vs, (float)__ldg(&v_head[lane + i * 32]), acc[i] * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_q8_batch(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (!d_q || !d_k_cache_q8 || !d_v_cache_q8 || !d_k_scales || !d_v_scales || !d_out) return -1;
    if (start_pos < 0 || start_pos > INT_MAX - batch_m) return -1;
    if (head_dim <= 0 || head_dim > 256 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) return -1;
    dim3 grid(num_heads, batch_m);
    bool flash_aligned = (head_dim == 128) &&
        (((uintptr_t)d_q & 15u) == 0) &&
        (((uintptr_t)d_k_cache_q8 & 15u) == 0) &&
        (((uintptr_t)d_v_cache_q8 & 15u) == 0) &&
        (((uintptr_t)d_out & 15u) == 0);
    if (flash_aligned && batch_m >= 2) {
        int q_tiles = (int)(((unsigned int)batch_m + 7u) >> 3);
        if (q_tiles > 65535) return -1;
        if ((num_heads / num_kv_heads) == 2) {
            dim3 fgrid(num_kv_heads, q_tiles);
            kernel_gqa_attention_kv_q8_flash_hd128_batch<true><<<fgrid, 256, 0, decode_stream()>>>(
                d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
                d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
            );
        } else {
            dim3 fgrid(num_heads, q_tiles);
            kernel_gqa_attention_kv_q8_flash_hd128_batch<false><<<fgrid, 256, 0, decode_stream()>>>(
                d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
                d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
            );
        }
    } else if (batch_m > 65535) {
        return -1;
    } else if (head_dim == 128 && oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q8)) {
        kernel_gqa_attention_kv_hd128_batch_impl<false><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
        );
    } else {
        kernel_gqa_attention_kv_q8_batch<<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
        );
    }
    return (int)cudaGetLastError();
}

// =============================================================================
// Phase 2.5: Tiled Shared-Memory FlashAttention-style BF16 Prefill
// Cooperatively stages K/V tiles (TILE_KV=16) in shared memory and reduces via
// online softmax to keep global memory traffic flat for long prompts.
// =============================================================================

__global__ void kernel_gqa_attention_kv_bf16_flash_batch(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int TILE_KV = 16;
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;

    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m || head_dim > 256) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;

    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;
    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    __shared__ __nv_bfloat16 s_k[TILE_KV][256];
    __shared__ __nv_bfloat16 s_v[TILE_KV][256];

    float max_w = -1e30f;
    float sum_w = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, seq_len - t0);
        // Cooperatively load K and V tiles into shared memory
        for (int idx = tid; idx < tile_len * head_dim; idx += NUM_WARPS * 32) {
            int row = idx / head_dim;
            int col = idx % head_dim;
            size_t base = (size_t)(t0 + row) * kv_stride + (size_t)kv_h * head_dim + col;
            s_k[row][col] = __ldg(&k_cache[base]);
            s_v[row][col] = __ldg(&v_cache[base]);
        }
        __syncthreads();

        for (int r = warp_id; r < tile_len; r += NUM_WARPS) {
            float dot = 0.0f;
            for (int i = 0; i < n_items; ++i) {
                dot = fmaf(q_reg[i], oktin_bf16_to_f32(s_k[r][lane + i * 32]), dot);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, offset);
            }
            float score = dot * scale;
            float new_max = fmaxf(max_w, score);
            float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
            float exp_cur = __expf(score - new_max);
            for (int i = 0; i < n_items; ++i) {
                acc[i] = fmaf(exp_cur, oktin_bf16_to_f32(s_v[r][lane + i * 32]), acc[i] * exp_old);
            }
            sum_w = fmaf(sum_w, exp_old, exp_cur);
            max_w = new_max;
        }
        __syncthreads();
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

__global__ void kernel_gqa_attention_kv_bf16_flash_batch_hd128_q4(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale,
    int use_vec16
) {
    constexpr int TILE_Q = 4;
    constexpr int TILE_KV = 32;
    constexpr int NUM_WARPS = 8;
    constexpr int BLOCK_THREADS = 256;
    constexpr int HD = 128;
    constexpr int ITEMS = 4;      // HD / 32
    constexpr int ROWS_PER_WARP = TILE_KV / NUM_WARPS; // 4

    int h = blockIdx.x;
    int m0 = blockIdx.y * TILE_Q;
    if (h >= num_heads || m0 >= batch_m) return;

    int valid_q = min(TILE_Q, batch_m - m0);
    int max_seq_len = start_pos + m0 + valid_q;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * HD;
    int kv_stride = num_kv_heads * HD;

    float q_reg[TILE_Q][ITEMS];
    float acc[TILE_Q][ITEMS];
    float max_w[TILE_Q];
    float sum_w[TILE_Q];
    #pragma unroll
    for (int ql = 0; ql < TILE_Q; ++ql) {
        max_w[ql] = -INFINITY;
        sum_w[ql] = 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            acc[ql][i] = 0.0f;
        }
        if (ql < valid_q) {
            const float* q_head = q + (size_t)(m0 + ql) * q_dim + (size_t)h * HD;
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                q_reg[ql][i] = __ldg(&q_head[lane + i * 32]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                q_reg[ql][i] = 0.0f;
            }
        }
    }

    // SMEM budget: 8192 + 8192 + 128 + 128 + 4096 = 20,736 B (~20.25 KB <= 48 KB)
    __shared__ __align__(16) __nv_bfloat16 s_k[TILE_KV][HD];
    __shared__ __align__(16) __nv_bfloat16 s_v[TILE_KV][HD];
    __shared__ float s_max[TILE_Q][NUM_WARPS];
    __shared__ float s_sum[TILE_Q][NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][HD];

    for (int t0 = 0; t0 < max_seq_len; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, max_seq_len - t0);
        if (use_vec16) {
            // 16 uint4s per row (16 * 8 BF16 = 128 BF16 = 256 bytes)
            int total_vec = tile_len * 16;
            for (int v = tid; v < total_vec; v += BLOCK_THREADS) {
                int row = v >> 4;
                int col = (v & 15) << 3;
                size_t base = (size_t)(t0 + row) * kv_stride + (size_t)kv_h * HD + col;
                *reinterpret_cast<uint4*>(&s_k[row][col]) =
                    __ldg(reinterpret_cast<const uint4*>(&k_cache[base]));
                *reinterpret_cast<uint4*>(&s_v[row][col]) =
                    __ldg(reinterpret_cast<const uint4*>(&v_cache[base]));
            }
        } else {
            int total_el = tile_len * HD;
            for (int idx = tid; idx < total_el; idx += BLOCK_THREADS) {
                int row = idx / HD;
                int col = idx % HD;
                size_t base = (size_t)(t0 + row) * kv_stride + (size_t)kv_h * HD + col;
                s_k[row][col] = __ldg(&k_cache[base]);
                s_v[row][col] = __ldg(&v_cache[base]);
            }
        }
        __syncthreads();

        // Compute per-query tile scores and rescale ONCE per tile
        #pragma unroll
        for (int ql = 0; ql < TILE_Q; ++ql) {
            if (ql < valid_q) {
                int m = m0 + ql;
                int causal_limit = start_pos + m;
                float sc[ROWS_PER_WARP];
                int row_idx[ROWS_PER_WARP];
                int rc = 0;
                float tile_max = -INFINITY;

                #pragma unroll
                for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
                    int r = warp_id + ri * NUM_WARPS;
                    if (r < tile_len && (t0 + r) <= causal_limit) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < ITEMS; ++i) {
                            dot = fmaf(q_reg[ql][i], oktin_bf16_to_f32(s_k[r][lane + i * 32]), dot);
                        }
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset >>= 1) {
                            dot += __shfl_xor_sync(0xffffffff, dot, offset);
                        }
                        float score = dot * scale;
                        sc[rc] = score;
                        row_idx[rc] = r;
                        if (score > tile_max) tile_max = score;
                        rc++;
                    }
                }

                if (rc > 0) {
                    float new_max = fmaxf(max_w[ql], tile_max);
                    float exp_old = (sum_w[ql] > 0.0f) ? __expf(max_w[ql] - new_max) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < ITEMS; ++i) {
                        acc[ql][i] *= exp_old;
                    }
                    float tile_sum = sum_w[ql] * exp_old;
                    for (int k = 0; k < rc; ++k) {
                        float w = __expf(sc[k] - new_max);
                        tile_sum += w;
                        int r = row_idx[k];
                        #pragma unroll
                        for (int i = 0; i < ITEMS; ++i) {
                            acc[ql][i] = fmaf(w, oktin_bf16_to_f32(s_v[r][lane + i * 32]), acc[ql][i]);
                        }
                    }
                    sum_w[ql] = tile_sum;
                    max_w[ql] = new_max;
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int ql = 0; ql < TILE_Q; ++ql) {
            s_max[ql][warp_id] = max_w[ql];
            s_sum[ql][warp_id] = sum_w[ql];
        }
    }

    // Sequential cross-warp reduction reusing s_acc[8][128]
    for (int ql = 0; ql < valid_q; ++ql) {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            s_acc[warp_id][lane + i * 32] = acc[ql][i];
        }
        __syncthreads(); // unconditional (all 256 threads)

        if (tid < HD) {
            float g_max = -INFINITY;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                if (s_sum[ql][w] > 0.0f && s_max[ql][w] > g_max) {
                    g_max = s_max[ql][w];
                }
            }
            float g_sum = 0.0f;
            float g_acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                if (s_sum[ql][w] > 0.0f) {
                    float alpha = __expf(s_max[ql][w] - g_max);
                    g_sum += s_sum[ql][w] * alpha;
                    g_acc += s_acc[w][tid] * alpha;
                }
            }
            int m = m0 + ql;
            out[(size_t)m * q_dim + (size_t)h * HD + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
        }
        __syncthreads(); // unconditional (outside if (tid < HD))
    }
}

} // extern "C"

template <bool IS_K8V4>
__global__ void kernel_gqa_attention_kv_hmma_fa2_hd128(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale,
    int g_per_cta
);

template <bool IS_K8V4>
static bool oktin_hmma_fa2_available();

static inline bool oktin_hmma_fa2_grid(
    int batch_m,
    int num_heads,
    int num_kv_heads,
    dim3& out_grid,
    int& out_g_per_cta
) {
    int kv_group = num_heads / num_kv_heads;
    // Keep 1 Q-head/CTA on short contexts (batch_m <= 64) to saturate large-SM GPUs.
    int g_per_cta = 1;
    if (batch_m > 64 && kv_group >= 4) {
        g_per_cta = 4;
    } else if (batch_m > 64 && kv_group >= 2) {
        g_per_cta = 2;
    }
    int tile_q = (4 / g_per_cta) * 16;
    int q_tiles = (int)(((unsigned int)batch_m + (unsigned int)(tile_q - 1)) / (unsigned int)tile_q);
    if (q_tiles > 65535 && g_per_cta > 1) {
        g_per_cta = 1;
        tile_q = 64;
        q_tiles = (int)(((unsigned int)batch_m + 63u) >> 6);
    }
    int g_tiles = (kv_group + g_per_cta - 1) / g_per_cta;
    if (q_tiles <= 0 || q_tiles > 65535 || g_tiles <= 0 || g_tiles > 65535) {
        return false;
    }
    out_grid = dim3((unsigned int)num_kv_heads, (unsigned int)q_tiles, (unsigned int)g_tiles);
    out_g_per_cta = g_per_cta;
    return true;
}

extern "C" {

int oktin_gqa_attention_kv_bf16_flash_batch(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m == 0) return 0;
    if (batch_m < 0) return -1;
    if (head_dim <= 0 || head_dim > 256) return -1;
    if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 || start_pos < 0) return -1;
    if (start_pos > INT_MAX - batch_m) return -1;
    if (!d_q || !d_k_cache_bf16 || !d_v_cache_bf16 || !d_out) return -1;
    if (head_dim == 128) {
        int aligned_16 = (((uintptr_t)d_k_cache_bf16 & 15u) == 0u)
                      && (((uintptr_t)d_v_cache_bf16 & 15u) == 0u);
        int q_aligned_8 = (((uintptr_t)d_q & 7u) == 0u) && (((uintptr_t)d_out & 7u) == 0u);
        if (batch_m >= 16 && aligned_16 && q_aligned_8 && oktin_hmma_fa2_available<false>()) {
            dim3 grid;
            int g_per_cta = 1;
            if (!oktin_hmma_fa2_grid(batch_m, num_heads, num_kv_heads, grid, g_per_cta)) return -1;
            kernel_gqa_attention_kv_hmma_fa2_hd128<false><<<grid, 128, 0, decode_stream()>>>(
                d_q, d_k_cache_bf16, d_v_cache_bf16, nullptr, nullptr,
                d_out, batch_m, start_pos, num_heads, num_kv_heads, scale, g_per_cta
            );
            return (int)cudaGetLastError();
        }
        int grid_y = (batch_m > INT_MAX - 3) ? -1 : (batch_m + 3) / 4;
        if (grid_y <= 0 || grid_y > 65535) return -1;
        dim3 grid(num_heads, grid_y);
        kernel_gqa_attention_kv_bf16_flash_batch_hd128_q4<<<grid, 256, 0, decode_stream()>>>(
            d_q,
            (const __nv_bfloat16*)d_k_cache_bf16,
            (const __nv_bfloat16*)d_v_cache_bf16,
            d_out, batch_m, start_pos, num_heads, num_kv_heads, scale, aligned_16
        );
        return (int)cudaGetLastError();
    }
    if (batch_m > 65535) return -1;
    dim3 grid(num_heads, batch_m);
    kernel_gqa_attention_kv_bf16_flash_batch<<<grid, 256, 0, decode_stream()>>>(
        d_q,
        (const __nv_bfloat16*)d_k_cache_bf16,
        (const __nv_bfloat16*)d_v_cache_bf16,
        d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
    );
    return (int)cudaGetLastError();
}

// =============================================================================
// Oktin v0.1.1: Hybrid k8v4 KV Cache kernels (K in INT8, V in packed INT4)
// Shrinks KV cache VRAM to 1.5 bytes/element (62.5% smaller than BF16, 25% smaller than Q8).
// =============================================================================

__global__ void kernel_rope_kv_append_k8v4_g(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float rms_eps
) {
    __shared__ float s_norm[8];
    int pos = d_params[1];
    int b = blockIdx.x;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        float* qh = q + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        int v_stride = num_kv_heads * half;
        float* kp = k + (size_t)kh * head_dim;
        const float* vp = v + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[idx];
        float v1 = vp[idx + half];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 7.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (7.0f / vm) : 0.0f;

        size_t k_base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[k_base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[k_base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));

        int qv0 = max(-8, min(7, __float2int_rn(v0 * ivs))) + 8;
        int qv1 = max(-8, min(7, __float2int_rn(v1 * ivs))) + 8;
        size_t v_base = (size_t)pos * v_stride + (size_t)kh * half;
        v_cache_q4[v_base + idx] = (uint8_t)((qv0 & 0x0F) | ((qv1 & 0x0F) << 4));

        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_k8v4_g(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, uint8_t* d_v_cache_q4,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim, const int* d_params,
    const void* d_q_norm_w, const void* d_k_norm_w, float rms_eps
) {
    int half = head_dim >> 1;
    if (half <= 0 || half > 256) return -1;
    kernel_rope_kv_append_k8v4_g<<<num_heads + num_kv_heads, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
        d_inv_freq, num_heads, num_kv_heads, head_dim, rotary_dim, d_params,
        (const __nv_bfloat16*)d_q_norm_w, (const __nv_bfloat16*)d_k_norm_w, rms_eps
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_rope_kv_append_k8v4_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    int8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const float* __restrict__ inv_freq,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float rms_eps
) {
    __shared__ float s_norm[8];
    int b = blockIdx.x;
    int m = blockIdx.y;
    int idx = threadIdx.x;
    int half = head_dim >> 1;
    if (m >= batch_m || idx >= half) return;
    int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? (rotary_dim >> 1) : half;

    int pos = start_pos + m;
    int i0, i1;
    float sin_a = 0.0f, cos_a = 1.0f;
    if (idx < rhalf) {
        i0 = idx;
        i1 = idx + rhalf;
        float angle = (float)pos * __ldg(&inv_freq[idx]);
        __sincosf(angle, &sin_a, &cos_a);
    } else {
        i0 = (rhalf << 1) + (idx - rhalf);
        i1 = i0 + (half - rhalf);
    }

    if (b < num_heads) {
        int q_dim = num_heads * head_dim;
        float* qh = q + (size_t)m * q_dim + (size_t)b * head_dim;
        float x0 = qh[i0];
        float x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cos_a - x1 * sin_a;
        qh[i1] = x1 * cos_a + x0 * sin_a;
    } else {
        int kh = b - num_heads;
        if (kh >= num_kv_heads) return;
        __shared__ float s_max_k[8];
        __shared__ float s_max_v[8];
        int kv_dim = num_kv_heads * head_dim;
        int v_stride = num_kv_heads * half;
        float* kp = k + (size_t)m * kv_dim + (size_t)kh * head_dim;
        const float* vp = v + (size_t)m * kv_dim + (size_t)kh * head_dim;
        float x0 = kp[i0];
        float x1 = kp[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
        float r0 = x0 * cos_a - x1 * sin_a;
        float r1 = x1 * cos_a + x0 * sin_a;
        kp[i0] = r0;
        kp[i1] = r1;
        float v0 = vp[idx];
        float v1 = vp[idx + half];

        float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
        float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
        float ks = km * (1.0f / 127.0f);
        float vs = vm * (1.0f / 7.0f);
        float iks = (km > 0.0f) ? (127.0f / km) : 0.0f;
        float ivs = (vm > 0.0f) ? (7.0f / vm) : 0.0f;

        size_t k_base = (size_t)pos * kv_dim + (size_t)kh * head_dim;
        k_cache_q8[k_base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
        k_cache_q8[k_base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));

        int qv0 = max(-8, min(7, __float2int_rn(v0 * ivs))) + 8;
        int qv1 = max(-8, min(7, __float2int_rn(v1 * ivs))) + 8;
        size_t v_base = (size_t)pos * v_stride + (size_t)kh * half;
        v_cache_q4[v_base + idx] = (uint8_t)((qv0 & 0x0F) | ((qv1 & 0x0F) << 4));

        if (idx == 0) {
            size_t s_idx = (size_t)pos * num_kv_heads + (size_t)kh;
            k_scales[s_idx] = ks;
            v_scales[s_idx] = vs;
        }
    }
}

int oktin_rope_kv_append_k8v4_batch(
    float* d_q, float* d_k, const float* d_v,
    int8_t* d_k_cache_q8, uint8_t* d_v_cache_q4,
    float* d_k_scales, float* d_v_scales,
    const float* d_inv_freq,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, int rotary_dim,
    const void* d_q_norm_w, const void* d_k_norm_w, float rms_eps
) {
    int half = head_dim >> 1;
    if (batch_m <= 0) return 0;
    if (half <= 0 || half > 256) return -1;
    dim3 grid(num_heads + num_kv_heads, batch_m);
    kernel_rope_kv_append_k8v4_batch<<<grid, half, 0, decode_stream()>>>(
        d_q, d_k, d_v, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
        d_inv_freq, batch_m, start_pos, num_heads, num_kv_heads, head_dim, rotary_dim,
        (const __nv_bfloat16*)d_q_norm_w, (const __nv_bfloat16*)d_k_norm_w, rms_eps
    );
    return (int)cudaGetLastError();
}

__device__ __forceinline__ void oktin_k8v4_v_accum(
    const uint8_t* __restrict__ v_head,
    float* acc,
    int n_items,
    int head_dim,
    int half,
    int lane,
    float ev,
    float exp_old
) {
    if ((head_dim & 63) == 0) {
        int half_iters = half >> 5;
        for (int i = 0; i < half_iters; ++i) {
            uint8_t packed = __ldg(&v_head[lane + i * 32]);
            int qlo = (int)(packed & 0x0F) - 8;
            int qhi = (int)(packed >> 4) - 8;
            acc[i] = fmaf(ev, (float)qlo, acc[i] * exp_old);
            acc[i + half_iters] = fmaf(ev, (float)qhi, acc[i + half_iters] * exp_old);
        }
    } else {
        for (int i = 0; i < n_items; ++i) {
            int d = lane + i * 32;
            uint8_t packed = __ldg(&v_head[(d < half) ? d : (d - half)]);
            int qv = (d < half) ? ((int)(packed & 0x0F) - 8) : ((int)((packed >> 4) & 0x0F) - 8);
            acc[i] = fmaf(ev, (float)qv, acc[i] * exp_old);
        }
    }
}

} // extern "C"

template <bool FUSE_Q8>
__global__ void kernel_gqa_attention_kv_quant_generic_impl(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    const int* __restrict__ d_params,
    float scale,
    int is_k8v4
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int h = blockIdx.x;
    if (h >= num_heads) return;
    int seq_len = d_params[2];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int half = head_dim >> 1;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * head_dim;
    int v_stride = num_kv_heads * half;
    const float* q_head = q + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        // Factor ks out of the dot loop (minor FP32 reassociation vs per-element k * ks).
        float score = dot * (ks * scale);
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        float ev = exp_cur * vs;
        if (is_k8v4) {
            const uint8_t* v_head = ((const uint8_t*)v_cache) + (size_t)t * v_stride + (size_t)kv_h * half;
            oktin_k8v4_v_accum(v_head, acc, n_items, head_dim, half, lane, ev, exp_old);
        } else {
            const int8_t* v_head = ((const int8_t*)v_cache) + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
            for (int i = 0; i < n_items; ++i) {
                acc[i] = fmaf(ev, (float)__ldg(&v_head[lane + i * 32]), acc[i] * exp_old);
            }
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    float out_val = 0.0f;
    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out_val = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
        if constexpr (!FUSE_Q8) {
            out[(size_t)h * head_dim + tid] = out_val;
        }
    }
    if constexpr (FUSE_Q8) {
        oktin_attn_pack_q8_g64(
            out_val, s_acc[0], out_pairs, out_scales, out_bias, h, tid, warp_id, lane, head_dim
        );
    }
}

extern "C" {

int oktin_gqa_attention_kv_k8v4_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale
) {
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0 || !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params)) return -1;
    if (head_dim == 128 && oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q4)) {
        kernel_gqa_attention_kv_hd128_g_impl<false, true><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out, nullptr, nullptr, nullptr,
            num_heads, num_kv_heads, d_params, scale
        );
    } else {
        kernel_gqa_attention_kv_quant_generic_impl<false><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out, nullptr, nullptr, nullptr,
            num_heads, num_kv_heads, head_dim, d_params, scale, 1
        );
    }
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv_k8v4_q8_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale
) {
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 63) != 0 || !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params)) return -1;
    if (head_dim == 128 && oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q4)) {
        kernel_gqa_attention_kv_hd128_g_impl<true, true><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias,
            num_heads, num_kv_heads, d_params, scale
        );
    } else {
        kernel_gqa_attention_kv_quant_generic_impl<true><<<num_heads, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias,
            num_heads, num_kv_heads, head_dim, d_params, scale, 1
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"

// ============================================================================
// FlashDecoding Split-K single-token decode attention (head_dim == 128, k8v4 & q8)
// ============================================================================

static constexpr int OKTIN_SPLITK_MAX = 128;

// Stage 1: Each CTA (blockIdx.x = head h, blockIdx.y = split s) scans a tile-aligned
// KV slice [t_begin, t_end) using 8 warps and writes partial (acc, m, l).
// For k8v4, the hoisted -8.0f zero-point bias is folded into acc before storing so
// Stage 2 needs no extra sum_wv buffer. Empty splits unconditionally zero d_split_l.
template <bool IS_K8V4>
__global__ void kernel_gqa_attention_kv_splitk_hd128(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ d_split_acc,
    float* __restrict__ d_split_m,
    float* __restrict__ d_split_l,
    int num_heads,
    int num_kv_heads,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    float scale,
    int split_k
) {
    constexpr int NUM_WARPS = 8;
    int h = blockIdx.x;
    int s = blockIdx.y;
    int seq_len = d_params[2];
    size_t ms_idx = (size_t)h * (size_t)split_k + (size_t)s;

    int raw_chunk = (seq_len > 0) ? ((seq_len + split_k - 1) / split_k) : 0;
    int chunk = ((raw_chunk + 31) / 32) * 32;
    if (chunk < 32) chunk = 32;
    int t_begin = s * chunk;
    if (seq_len <= 0 || t_begin >= seq_len) {
        if (threadIdx.x == 0) {
            d_split_m[ms_idx] = -1e30f;
            d_split_l[ms_idx] = 0.0f;
        }
        return;
    }
    int t_end = t_begin + chunk;
    if (t_end > seq_len) t_end = seq_len;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int kv_stride = num_kv_heads * 128;
    const float* q_head = q + (size_t)h * 128;

    float4 qv = __ldg(&((const float4*)q_head)[lane]);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max_w = -1e30f;
    float sum_w = 0.0f;
    [[maybe_unused]] float sum_wv = 0.0f;
    [[maybe_unused]] int v_shift = (lane >> 4) << 2;
    [[maybe_unused]] int v_lane = lane & 15;

    for (int t = t_begin + warp_id; t < t_end; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * 128;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);
        char4 k4 = __ldg(&((const char4*)k_head)[lane]);
        float dot = fmaf(qv.x, (float)k4.x, 0.0f);
        dot = fmaf(qv.y, (float)k4.y, dot);
        dot = fmaf(qv.z, (float)k4.z, dot);
        dot = fmaf(qv.w, (float)k4.w, dot);
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * (ks * scale);
        float exp_old, exp_cur;
        if (score > max_w) {
            exp_old = (sum_w > 0.0f) ? exp2f((max_w - score) * 1.4426950408889634f) : 0.0f;
            exp_cur = 1.0f;
            max_w = score;
        } else {
            exp_old = 1.0f;
            exp_cur = exp2f((score - max_w) * 1.4426950408889634f);
        }
        float ev = exp_cur * vs;
        if constexpr (IS_K8V4) {
            int v_stride = num_kv_heads * 64;
            const uint8_t* v_head = ((const uint8_t*)v_cache) + (size_t)t * v_stride + (size_t)kv_h * 64;
            uint32_t pk = __ldg(&((const uint32_t*)v_head)[v_lane]) >> v_shift;
            a0 = fmaf(ev, (float)(pk & 0x0Fu), a0 * exp_old);
            a1 = fmaf(ev, (float)((pk >> 8) & 0x0Fu), a1 * exp_old);
            a2 = fmaf(ev, (float)((pk >> 16) & 0x0Fu), a2 * exp_old);
            a3 = fmaf(ev, (float)((pk >> 24) & 0x0Fu), a3 * exp_old);
            sum_wv = fmaf(sum_wv, exp_old, ev);
        } else {
            const int8_t* v_head = ((const int8_t*)v_cache) + (size_t)t * kv_stride + (size_t)kv_h * 128;
            char4 v4 = __ldg(&((const char4*)v_head)[lane]);
            a0 = fmaf(ev, (float)v4.x, a0 * exp_old);
            a1 = fmaf(ev, (float)v4.y, a1 * exp_old);
            a2 = fmaf(ev, (float)v4.z, a2 * exp_old);
            a3 = fmaf(ev, (float)v4.w, a3 * exp_old);
        }
        sum_w = fmaf(sum_w, exp_old, exp_cur);
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    [[maybe_unused]] __shared__ float s_sum_wv[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][128];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
        if constexpr (IS_K8V4) {
            s_sum_wv[warp_id] = sum_wv;
        }
    }
    int base_d = lane << 2;
    s_acc[warp_id][base_d] = a0;
    s_acc[warp_id][base_d + 1] = a1;
    s_acc[warp_id][base_d + 2] = a2;
    s_acc[warp_id][base_d + 3] = a3;
    __syncthreads();

    if (tid < 128) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        [[maybe_unused]] float g_sum_wv = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                if constexpr (IS_K8V4) {
                    g_sum_wv += s_sum_wv[w] * alpha;
                }
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        if constexpr (IS_K8V4) {
            g_acc -= 8.0f * g_sum_wv;
        }
        d_split_acc[ms_idx * 128 + tid] = g_acc;
        if (tid == 0) {
            d_split_m[ms_idx] = g_max;
            d_split_l[ms_idx] = g_sum;
        }
    }
}

// Generalized runtime-loop GQA Split-K Stage 1 (head_dim == 128, 2 <= gqa_ratio <= 8).
// Launches grid(num_kv_heads, split_k) so each KV token is loaded/dequantized ONCE
// and shared across all gqa_ratio query heads in the group. Writes the exact same
// d_split_acc / d_split_m / d_split_l layout as kernel_gqa_attention_kv_splitk_hd128.
template <bool IS_K8V4>
__global__ void kernel_gqa_attention_kv_splitk_gqa_hd128(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ d_split_acc,
    float* __restrict__ d_split_m,
    float* __restrict__ d_split_l,
    int num_heads,
    int num_kv_heads,
    const int* __restrict__ d_params, // [token_id, pos, seq_len]
    float scale,
    int split_k
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_GQA = 8;
    int kv_h = blockIdx.x;
    int s = blockIdx.y;
    int gqa_ratio = num_heads / num_kv_heads;
    int h_base = kv_h * gqa_ratio;
    int seq_len = d_params[2];

    int raw_chunk = (seq_len > 0) ? ((seq_len + split_k - 1) / split_k) : 0;
    int chunk = ((raw_chunk + 31) / 32) * 32;
    if (chunk < 32) chunk = 32;
    int t_begin = s * chunk;
    if (seq_len <= 0 || t_begin >= seq_len) {
        if (threadIdx.x == 0) {
            for (int g = 0; g < gqa_ratio; ++g) {
                size_t ms_idx = (size_t)(h_base + g) * (size_t)split_k + (size_t)s;
                d_split_m[ms_idx] = -1e30f;
                d_split_l[ms_idx] = 0.0f;
            }
        }
        return;
    }
    int t_end = t_begin + chunk;
    if (t_end > seq_len) t_end = seq_len;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int kv_stride = num_kv_heads * 128;

    float4 qv[MAX_GQA];
    float a0[MAX_GQA], a1[MAX_GQA], a2[MAX_GQA], a3[MAX_GQA];
    float max_w[MAX_GQA], sum_w[MAX_GQA];
    [[maybe_unused]] float sum_wv[MAX_GQA];
    #pragma unroll
    for (int g = 0; g < MAX_GQA; ++g) {
        if (g < gqa_ratio) {
            qv[g] = __ldg(&((const float4*)(q + (size_t)(h_base + g) * 128))[lane]);
        } else {
            qv[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        a0[g] = 0.0f; a1[g] = 0.0f; a2[g] = 0.0f; a3[g] = 0.0f;
        max_w[g] = -1e30f;
        sum_w[g] = 0.0f;
        sum_wv[g] = 0.0f;
    }
    [[maybe_unused]] int v_shift = (lane >> 4) << 2;
    [[maybe_unused]] int v_lane = lane & 15;

    for (int t = t_begin + warp_id; t < t_end; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * 128;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]) * scale;
        float vs = __ldg(&v_scales[s_idx]);
        char4 k4 = __ldg(&((const char4*)k_head)[lane]);
        float kx = (float)k4.x, ky = (float)k4.y, kz = (float)k4.z, kw = (float)k4.w;

        float vx, vy, vz, vw;
        if constexpr (IS_K8V4) {
            int v_stride = num_kv_heads * 64;
            const uint8_t* v_head = ((const uint8_t*)v_cache) + (size_t)t * v_stride + (size_t)kv_h * 64;
            uint32_t pk = __ldg(&((const uint32_t*)v_head)[v_lane]) >> v_shift;
            vx = (float)(pk & 0x0Fu);
            vy = (float)((pk >> 8) & 0x0Fu);
            vz = (float)((pk >> 16) & 0x0Fu);
            vw = (float)((pk >> 24) & 0x0Fu);
        } else {
            const int8_t* v_head = ((const int8_t*)v_cache) + (size_t)t * kv_stride + (size_t)kv_h * 128;
            char4 v4 = __ldg(&((const char4*)v_head)[lane]);
            vx = (float)v4.x; vy = (float)v4.y; vz = (float)v4.z; vw = (float)v4.w;
        }

        #pragma unroll
        for (int g = 0; g < MAX_GQA; ++g) {
            if (g < gqa_ratio) {
                float dot = fmaf(qv[g].x, kx, fmaf(qv[g].y, ky, fmaf(qv[g].z, kz, qv[g].w * kw)));
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, offset);
                }
                float score = dot * ks;
                float exp_old, exp_cur;
                if (score > max_w[g]) {
                    exp_old = (sum_w[g] > 0.0f) ? exp2f((max_w[g] - score) * 1.4426950408889634f) : 0.0f;
                    exp_cur = 1.0f;
                    max_w[g] = score;
                } else {
                    exp_old = 1.0f;
                    exp_cur = exp2f((score - max_w[g]) * 1.4426950408889634f);
                }
                float ev = exp_cur * vs;
                a0[g] = fmaf(ev, vx, a0[g] * exp_old);
                a1[g] = fmaf(ev, vy, a1[g] * exp_old);
                a2[g] = fmaf(ev, vz, a2[g] * exp_old);
                a3[g] = fmaf(ev, vw, a3[g] * exp_old);
                sum_w[g] = fmaf(sum_w[g], exp_old, exp_cur);
                if constexpr (IS_K8V4) {
                    sum_wv[g] = fmaf(sum_wv[g], exp_old, ev);
                }
            }
        }
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    [[maybe_unused]] __shared__ float s_sum_wv[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][128];
    int base_d = lane << 2;

    #pragma unroll
    for (int g = 0; g < MAX_GQA; ++g) {
        if (g >= gqa_ratio) break;
        if (lane == 0) {
            s_max[warp_id] = max_w[g];
            s_sum[warp_id] = sum_w[g];
            if constexpr (IS_K8V4) {
                s_sum_wv[warp_id] = sum_wv[g];
            }
        }
        s_acc[warp_id][base_d] = a0[g];
        s_acc[warp_id][base_d + 1] = a1[g];
        s_acc[warp_id][base_d + 2] = a2[g];
        s_acc[warp_id][base_d + 3] = a3[g];
        __syncthreads();

        if (tid < 128) {
            float g_max = -1e30f;
            for (int w = 0; w < NUM_WARPS; ++w) {
                if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
            }
            float g_sum = 0.0f;
            [[maybe_unused]] float g_sum_wv = 0.0f;
            float g_acc = 0.0f;
            for (int w = 0; w < NUM_WARPS; ++w) {
                if (s_sum[w] > 0.0f) {
                    float alpha = __expf(s_max[w] - g_max);
                    g_sum += s_sum[w] * alpha;
                    if constexpr (IS_K8V4) {
                        g_sum_wv += s_sum_wv[w] * alpha;
                    }
                    g_acc += s_acc[w][tid] * alpha;
                }
            }
            if constexpr (IS_K8V4) {
                g_acc -= 8.0f * g_sum_wv;
            }
            size_t ms_idx = (size_t)(h_base + g) * (size_t)split_k + (size_t)s;
            d_split_acc[ms_idx * 128 + tid] = g_acc;
            if (tid == 0) {
                d_split_m[ms_idx] = g_max;
                d_split_l[ms_idx] = g_sum;
            }
        }
        __syncthreads();
    }
}

// Stage 2: Reduces across split_k partial results per head (128 threads = 4 warps).
// Shared by both q8 and k8v4; optionally fuses Q8_G64 output packing via oktin_attn_pack_q8_g64.
template <bool FUSE_Q8>
__global__ void kernel_gqa_attention_kv_splitk_reduce_hd128(
    const float* __restrict__ d_split_acc,
    const float* __restrict__ d_split_m,
    const float* __restrict__ d_split_l,
    float* __restrict__ out,
    int2* __restrict__ out_pairs,
    float* __restrict__ out_scales,
    float* __restrict__ out_bias,
    int split_k
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    size_t base_idx = (size_t)h * (size_t)split_k;

    float g_max = -1e30f;
    for (int s = 0; s < split_k; ++s) {
        float ls = __ldg(&d_split_l[base_idx + s]);
        float ms = __ldg(&d_split_m[base_idx + s]);
        if (ls > 0.0f && ms > g_max) g_max = ms;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        float ls = __ldg(&d_split_l[base_idx + s]);
        if (ls > 0.0f) {
            float alpha = __expf(__ldg(&d_split_m[base_idx + s]) - g_max);
            g_sum += ls * alpha;
            g_acc += __ldg(&d_split_acc[(base_idx + s) * 128 + tid]) * alpha;
        }
    }
    float out_val = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    if constexpr (!FUSE_Q8) {
        out[(size_t)h * 128 + tid] = out_val;
    } else {
        __shared__ float s_out[128];
        oktin_attn_pack_q8_g64(
            out_val, s_out, out_pairs, out_scales, out_bias, h, tid, tid >> 5, tid & 31, 128
        );
    }
}

extern "C" {

int oktin_cuda_sm_count(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
    return sm_count;
}

int oktin_gqa_attention_kv_k8v4_splitk_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    float* d_split_acc,
    float* d_split_m,
    float* d_split_l,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale, int split_k
) {
    if (head_dim != 128 || split_k < 1 || split_k > OKTIN_SPLITK_MAX ||
        !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params) ||
        !oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q4) ||
        d_k_scales == nullptr || d_v_scales == nullptr ||
        d_out == nullptr || d_split_acc == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return -1;
    }
    if (split_k == 1) {
        return oktin_gqa_attention_kv_k8v4_g(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out, num_heads, num_kv_heads, head_dim, d_params, scale
        );
    }
    int gqa_ratio = num_heads / num_kv_heads;
    int min_ctas = oktin_cuda_sm_count() / 2;
    if (min_ctas < 32) min_ctas = 32;
    if (gqa_ratio >= 2 && gqa_ratio <= 8 && (num_kv_heads * split_k) >= min_ctas) {
        dim3 grid((unsigned)num_kv_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_gqa_hd128<true><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    } else {
        dim3 grid((unsigned)num_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_hd128<true><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    }
    kernel_gqa_attention_kv_splitk_reduce_hd128<false><<<num_heads, 128, 0, decode_stream()>>>(
        d_split_acc, d_split_m, d_split_l,
        d_out, nullptr, nullptr, nullptr, split_k
    );
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv_k8v4_q8_splitk_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    float* d_split_acc,
    float* d_split_m,
    float* d_split_l,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale, int split_k
) {
    if (head_dim != 128 || split_k < 1 || split_k > OKTIN_SPLITK_MAX ||
        !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params) ||
        !oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q4) ||
        d_k_scales == nullptr || d_v_scales == nullptr ||
        d_out_pairs == nullptr || d_out_scales == nullptr || d_out_bias == nullptr ||
        d_split_acc == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return -1;
    }
    if (split_k == 1) {
        return oktin_gqa_attention_kv_k8v4_q8_g(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out_pairs, d_out_scales, d_out_bias, num_heads, num_kv_heads, head_dim, d_params, scale
        );
    }
    int gqa_ratio = num_heads / num_kv_heads;
    int min_ctas = oktin_cuda_sm_count() / 2;
    if (min_ctas < 32) min_ctas = 32;
    if (gqa_ratio >= 2 && gqa_ratio <= 8 && (num_kv_heads * split_k) >= min_ctas) {
        dim3 grid((unsigned)num_kv_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_gqa_hd128<true><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    } else {
        dim3 grid((unsigned)num_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_hd128<true><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    }
    kernel_gqa_attention_kv_splitk_reduce_hd128<true><<<num_heads, 128, 0, decode_stream()>>>(
        d_split_acc, d_split_m, d_split_l,
        nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias, split_k
    );
    return (int)cudaGetLastError();
}

__global__ void kernel_gqa_attention_kv_bf16_splitk_hd128(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ split_acc,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int num_heads,
    int num_kv_heads,
    const int* __restrict__ d_params,
    float scale,
    int split_k
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int seq_len = d_params[1] + 1;
    const int kv_dim = num_kv_heads * 128;
    const int kvh = h / (num_heads / num_kv_heads);

    const int chunk = (seq_len + split_k - 1) / split_k;
    const int t_start = s * chunk;
    const int t_end = min(seq_len, t_start + chunk);

    __shared__ float s_q[128];

    if (tid < 128) {
        s_q[tid] = q[h * 128 + tid] * scale;
    }
    __syncthreads();

    const int part_idx = h * split_k + s;
    float* acc_ptr = split_acc + part_idx * 128;

    if (t_start >= t_end) {
        if (tid < 128) acc_ptr[tid] = 0.0f;
        if (tid == 0) {
            split_m[part_idx] = -INFINITY;
            split_l[part_idx] = 0.0f;
        }
        return;
    }

    // 8 warps split the token range; each lane holds 4 elements of head_dim=128.
    const int d0 = lane * 4;
    const float q0 = s_q[d0 + 0];
    const float q1 = s_q[d0 + 1];
    const float q2 = s_q[d0 + 2];
    const float q3 = s_q[d0 + 3];

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp; t < t_end; t += 8) {
        const __nv_bfloat16* k_row = k_cache + (size_t)t * kv_dim + kvh * 128 + d0;
        const __nv_bfloat16* v_row = v_cache + (size_t)t * kv_dim + kvh * 128 + d0;
        float dot = q0 * __bfloat162float(k_row[0])
                  + q1 * __bfloat162float(k_row[1])
                  + q2 * __bfloat162float(k_row[2])
                  + q3 * __bfloat162float(k_row[3]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float m_new = fmaxf(m_w, dot);
        float alpha = __expf(m_w - m_new);
        float p = __expf(dot - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(v_row[0]);
        o1 = o1 * alpha + p * __bfloat162float(v_row[1]);
        o2 = o2 * alpha + p * __bfloat162float(v_row[2]);
        o3 = o3 * alpha + p * __bfloat162float(v_row[3]);
        m_w = m_new;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8 * 128];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    s_o[warp * 128 + d0 + 0] = o0;
    s_o[warp * 128 + d0 + 1] = o1;
    s_o[warp * 128 + d0 + 2] = o2;
    s_o[warp * 128 + d0 + 3] = o3;
    __syncthreads();

    if (tid < 128) {
        float m_tot = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m_tot = fmaxf(m_tot, s_m[w]);
        }
        float l_tot = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float lw = s_l[w];
            if (lw > 0.0f) {
                float coeff = __expf(s_m[w] - m_tot);
                l_tot += lw * coeff;
                acc += s_o[w * 128 + tid] * coeff;
            }
        }
        acc_ptr[tid] = acc;
        if (tid == 0) {
            split_m[part_idx] = m_tot;
            split_l[part_idx] = l_tot;
        }
    }
}

extern "C" int oktin_gqa_attention_kv_bf16_splitk_g(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    float* d_out,
    float* d_split_acc,
    float* d_split_m,
    float* d_split_l,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale, int split_k
) {
    if (head_dim != 128 || split_k < 1 || split_k > OKTIN_SPLITK_MAX ||
        !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params) ||
        d_q == nullptr || d_k_cache_bf16 == nullptr || d_v_cache_bf16 == nullptr ||
        d_out == nullptr || d_split_acc == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return -1;
    }
    if (split_k == 1) {
        return oktin_gqa_attention_kv_bf16_g(
            d_q, d_k_cache_bf16, d_v_cache_bf16, d_out, num_heads, num_kv_heads, head_dim, d_params, scale
        );
    }
    dim3 grid((unsigned)num_heads, (unsigned)split_k);
    kernel_gqa_attention_kv_bf16_splitk_hd128<<<grid, 256, 0, decode_stream()>>>(
        d_q, (const __nv_bfloat16*)d_k_cache_bf16, (const __nv_bfloat16*)d_v_cache_bf16,
        d_split_acc, d_split_m, d_split_l,
        num_heads, num_kv_heads, d_params, scale, split_k
    );
    kernel_gqa_attention_kv_splitk_reduce_hd128<false><<<num_heads, 128, 0, decode_stream()>>>(
        d_split_acc, d_split_m, d_split_l,
        d_out, nullptr, nullptr, nullptr, split_k
    );
    return (int)cudaGetLastError();
}

extern "C" int oktin_gqa_attention_kv_bf16_q8_splitk_g(
    const float* d_q,
    const void* d_k_cache_bf16,
    const void* d_v_cache_bf16,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    float* d_split_acc,
    float* d_split_m,
    float* d_split_l,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale, int split_k
) {
    if (head_dim != 128 || split_k < 1 || split_k > OKTIN_SPLITK_MAX ||
        !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params) ||
        d_q == nullptr || d_k_cache_bf16 == nullptr || d_v_cache_bf16 == nullptr ||
        d_out_pairs == nullptr || d_out_scales == nullptr || d_out_bias == nullptr ||
        d_split_acc == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return -1;
    }
    if (split_k == 1) {
        return oktin_gqa_attention_kv_bf16_q8_g(
            d_q, d_k_cache_bf16, d_v_cache_bf16,
            d_out_pairs, d_out_scales, d_out_bias,
            num_heads, num_kv_heads, head_dim, d_params, scale
        );
    }
    dim3 grid((unsigned)num_heads, (unsigned)split_k);
    kernel_gqa_attention_kv_bf16_splitk_hd128<<<grid, 256, 0, decode_stream()>>>(
        d_q, (const __nv_bfloat16*)d_k_cache_bf16, (const __nv_bfloat16*)d_v_cache_bf16,
        d_split_acc, d_split_m, d_split_l,
        num_heads, num_kv_heads, d_params, scale, split_k
    );
    kernel_gqa_attention_kv_splitk_reduce_hd128<true><<<num_heads, 128, 0, decode_stream()>>>(
        d_split_acc, d_split_m, d_split_l,
        nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias, split_k
    );
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv_q8_splitk_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    float* d_split_acc,
    float* d_split_m,
    float* d_split_l,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale, int split_k
) {
    if (head_dim != 128 || split_k < 1 || split_k > OKTIN_SPLITK_MAX ||
        !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params) ||
        !oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q8) ||
        d_k_scales == nullptr || d_v_scales == nullptr ||
        d_out == nullptr || d_split_acc == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return -1;
    }
    if (split_k == 1) {
        return oktin_gqa_attention_kv_q8_g(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_out, num_heads, num_kv_heads, head_dim, d_params, scale
        );
    }
    int gqa_ratio = num_heads / num_kv_heads;
    int min_ctas = oktin_cuda_sm_count() / 2;
    if (min_ctas < 32) min_ctas = 32;
    if (gqa_ratio >= 2 && gqa_ratio <= 8 && (num_kv_heads * split_k) >= min_ctas) {
        dim3 grid((unsigned)num_kv_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_gqa_hd128<false><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    } else {
        dim3 grid((unsigned)num_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_hd128<false><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    }
    kernel_gqa_attention_kv_splitk_reduce_hd128<false><<<num_heads, 128, 0, decode_stream()>>>(
        d_split_acc, d_split_m, d_split_l,
        d_out, nullptr, nullptr, nullptr, split_k
    );
    return (int)cudaGetLastError();
}

int oktin_gqa_attention_kv_q8_q8_splitk_g(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const int8_t* d_v_cache_q8,
    const float* d_k_scales,
    const float* d_v_scales,
    void* d_out_pairs,
    float* d_out_scales,
    float* d_out_bias,
    float* d_split_acc,
    float* d_split_m,
    float* d_split_l,
    int num_heads, int num_kv_heads, int head_dim, const int* d_params, float scale, int split_k
) {
    if (head_dim != 128 || split_k < 1 || split_k > OKTIN_SPLITK_MAX ||
        !oktin_valid_gqa_args(num_heads, num_kv_heads, d_params) ||
        !oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q8) ||
        d_k_scales == nullptr || d_v_scales == nullptr ||
        d_out_pairs == nullptr || d_out_scales == nullptr || d_out_bias == nullptr ||
        d_split_acc == nullptr || d_split_m == nullptr || d_split_l == nullptr) {
        return -1;
    }
    if (split_k == 1) {
        return oktin_gqa_attention_kv_q8_q8_g(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_out_pairs, d_out_scales, d_out_bias, num_heads, num_kv_heads, head_dim, d_params, scale
        );
    }
    int gqa_ratio = num_heads / num_kv_heads;
    int min_ctas = oktin_cuda_sm_count() / 2;
    if (min_ctas < 32) min_ctas = 32;
    if (gqa_ratio >= 2 && gqa_ratio <= 8 && (num_kv_heads * split_k) >= min_ctas) {
        dim3 grid((unsigned)num_kv_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_gqa_hd128<false><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    } else {
        dim3 grid((unsigned)num_heads, (unsigned)split_k);
        kernel_gqa_attention_kv_splitk_hd128<false><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q8, d_k_scales, d_v_scales,
            d_split_acc, d_split_m, d_split_l,
            num_heads, num_kv_heads, d_params, scale, split_k
        );
    }
    kernel_gqa_attention_kv_splitk_reduce_hd128<true><<<num_heads, 128, 0, decode_stream()>>>(
        d_split_acc, d_split_m, d_split_l,
        nullptr, (int2*)d_out_pairs, d_out_scales, d_out_bias, split_k
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// Tiled shared-memory k8v4 FlashAttention for head_dim == 128:
// Each block covers TILE_Q=8 consecutive query tokens (1 warp per token) and stages
// TILE_KV=32 K (INT8, 4 KiB) and V (packed INT4, 2 KiB) rows via cooperative int4 loads (6.25 KiB smem).
// Combines hoisted -8 zero-point bias (sum_wv), single uint32_t nibble shift, and optional GQA-2 reuse.
template <bool IS_GQA2>
__global__ void kernel_gqa_attention_kv_k8v4_flash_hd128_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale
) {
    constexpr int TILE_Q = 8;
    constexpr int TILE_KV = 32;
    int bx = blockIdx.x;
    int m_base = blockIdx.y * TILE_Q;
    if (m_base >= batch_m) return;
    if constexpr (IS_GQA2) {
        if (bx >= num_kv_heads) return;
    } else {
        if (bx >= num_heads) return;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int m = m_base + warp_id;
    bool q_valid = (m < batch_m);
    int seq_len = q_valid ? (start_pos + m + 1) : 0;
    int max_seq_in_tile = start_pos + min(batch_m, m_base + TILE_Q);
    int q_dim = num_heads * 128;
    int kv_stride = num_kv_heads * 128;
    int v_stride = num_kv_heads * 64;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = IS_GQA2 ? bx : (bx / (kv_group > 0 ? kv_group : 1));
    int h0 = IS_GQA2 ? (bx * 2) : bx;
    [[maybe_unused]] int h1 = IS_GQA2 ? (h0 + 1) : bx;
    int v_shift = (lane >> 4) << 2;
    int v_lane = lane & 15;

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    [[maybe_unused]] float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (q_valid) {
        q0 = __ldg(&((const float4*)(q + (size_t)m * q_dim + (size_t)h0 * 128))[lane]);
        if constexpr (IS_GQA2) {
            q1 = __ldg(&((const float4*)(q + (size_t)m * q_dim + (size_t)h1 * 128))[lane]);
        }
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max0 = -1e30f, sum0 = 0.0f, wv0 = 0.0f;
    [[maybe_unused]] float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    [[maybe_unused]] float max1 = -1e30f, sum1 = 0.0f, wv1 = 0.0f;

    __shared__ __align__(16) int8_t s_k[TILE_KV][128];
    __shared__ __align__(16) uint8_t s_v[TILE_KV][64];
    __shared__ float s_ks[TILE_KV];
    __shared__ float s_vs[TILE_KV];

    for (int t0 = 0; t0 < max_seq_in_tile; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, max_seq_in_tile - t0);
        int r_k = tid >> 3;
        int c_k = tid & 7;
        if (r_k < tile_len) {
            const int4* kp = (const int4*)(k_cache_q8 + (size_t)(t0 + r_k) * kv_stride + (size_t)kv_h * 128);
            ((int4*)s_k[r_k])[c_k] = __ldg(&kp[c_k]);
        }
        if (tid < 128) {
            int r_v = tid >> 2;
            int c_v = tid & 3;
            if (r_v < tile_len) {
                const int4* vp = (const int4*)(v_cache_q4 + (size_t)(t0 + r_v) * v_stride + (size_t)kv_h * 64);
                ((int4*)s_v[r_v])[c_v] = __ldg(&vp[c_v]);
            }
        }
        if (tid < tile_len) {
            size_t si = (size_t)(t0 + tid) * num_kv_heads + (size_t)kv_h;
            s_ks[tid] = __ldg(&k_scales[si]);
            s_vs[tid] = __ldg(&v_scales[si]);
        }
        __syncthreads();

        if (q_valid && t0 < seq_len) {
            int r_end = min(tile_len, seq_len - t0);
            for (int r = 0; r < r_end; ++r) {
                char4 k4 = ((const char4*)s_k[r])[lane];
                float kx = (float)k4.x, ky = (float)k4.y, kz = (float)k4.z, kw = (float)k4.w;
                float d0 = fmaf(q0.x, kx, fmaf(q0.y, ky, fmaf(q0.z, kz, q0.w * kw)));
                uint32_t pk = ((const uint32_t*)s_v[r])[v_lane] >> v_shift;
                float vx = (float)(pk & 0x0Fu);
                float vy = (float)((pk >> 8) & 0x0Fu);
                float vz = (float)((pk >> 16) & 0x0Fu);
                float vw = (float)((pk >> 24) & 0x0Fu);
                if constexpr (IS_GQA2) {
                    float d1 = fmaf(q1.x, kx, fmaf(q1.y, ky, fmaf(q1.z, kz, q1.w * kw)));
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffff, d0, off);
                        d1 += __shfl_xor_sync(0xffffffff, d1, off);
                    }
                    float ks_s = s_ks[r] * scale;
                    float vs = s_vs[r];
                    float s0 = d0 * ks_s, s1 = d1 * ks_s;
                    float nm0 = fmaxf(max0, s0), nm1 = fmaxf(max1, s1);
                    float eo0 = (sum0 > 0.0f) ? __expf(max0 - nm0) : 0.0f;
                    float eo1 = (sum1 > 0.0f) ? __expf(max1 - nm1) : 0.0f;
                    float ec0 = __expf(s0 - nm0), ec1 = __expf(s1 - nm1);
                    float ev0 = ec0 * vs, ev1 = ec1 * vs;
                    a0 = fmaf(ev0, vx, a0 * eo0); a1 = fmaf(ev0, vy, a1 * eo0);
                    a2 = fmaf(ev0, vz, a2 * eo0); a3 = fmaf(ev0, vw, a3 * eo0);
                    b0 = fmaf(ev1, vx, b0 * eo1); b1 = fmaf(ev1, vy, b1 * eo1);
                    b2 = fmaf(ev1, vz, b2 * eo1); b3 = fmaf(ev1, vw, b3 * eo1);
                    sum0 = fmaf(sum0, eo0, ec0); wv0 = fmaf(wv0, eo0, ev0); max0 = nm0;
                    sum1 = fmaf(sum1, eo1, ec1); wv1 = fmaf(wv1, eo1, ev1); max1 = nm1;
                } else {
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor_sync(0xffffffff, d0, off);
                    }
                    float s0 = d0 * (s_ks[r] * scale);
                    float nm0 = fmaxf(max0, s0);
                    float eo0 = (sum0 > 0.0f) ? __expf(max0 - nm0) : 0.0f;
                    float ec0 = __expf(s0 - nm0);
                    float ev0 = ec0 * s_vs[r];
                    a0 = fmaf(ev0, vx, a0 * eo0); a1 = fmaf(ev0, vy, a1 * eo0);
                    a2 = fmaf(ev0, vz, a2 * eo0); a3 = fmaf(ev0, vw, a3 * eo0);
                    sum0 = fmaf(sum0, eo0, ec0); wv0 = fmaf(wv0, eo0, ev0); max0 = nm0;
                }
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        if (sum0 > 0.0f) {
            float i0 = 1.0f / sum0;
            float b0_bias = 8.0f * wv0;
            ((float4*)(out + (size_t)m * q_dim + (size_t)h0 * 128))[lane] = make_float4(
                (a0 - b0_bias) * i0, (a1 - b0_bias) * i0, (a2 - b0_bias) * i0, (a3 - b0_bias) * i0
            );
        } else {
            ((float4*)(out + (size_t)m * q_dim + (size_t)h0 * 128))[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if constexpr (IS_GQA2) {
            if (sum1 > 0.0f) {
                float i1 = 1.0f / sum1;
                float b1_bias = 8.0f * wv1;
                ((float4*)(out + (size_t)m * q_dim + (size_t)h1 * 128))[lane] = make_float4(
                    (b0 - b1_bias) * i1, (b1 - b1_bias) * i1, (b2 - b1_bias) * i1, (b3 - b1_bias) * i1
                );
            } else {
                ((float4*)(out + (size_t)m * q_dim + (size_t)h1 * 128))[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
}

// GQA-4 variant for Turing sm_75 (e.g. Tesla T4 with Qwen3-4B / Qwen3-8B: 32 heads, 8 kv_heads).
// Shares each cooperative TILE_KV=32 K/V load across 4 query heads (4x less KV traffic & unpacking).
__global__ void kernel_gqa_attention_kv_k8v4_flash_hd128_gqa4_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale
) {
    constexpr int TILE_Q = 8;
    constexpr int TILE_KV = 32;
    int kv_h = blockIdx.x;
    int m_base = blockIdx.y * TILE_Q;
    if (m_base >= batch_m || kv_h >= num_kv_heads) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int m = m_base + warp_id;
    bool q_valid = (m < batch_m);
    int seq_len = q_valid ? (start_pos + m + 1) : 0;
    int max_seq_in_tile = start_pos + min(batch_m, m_base + TILE_Q);
    int q_dim = num_heads * 128;
    int kv_stride = num_kv_heads * 128;
    int v_stride = num_kv_heads * 64;
    int h0 = kv_h * 4;
    int v_shift = (lane >> 4) << 2;
    int v_lane = lane & 15;

    float4 qv[4];
    float a0[4] = {0}, a1[4] = {0}, a2[4] = {0}, a3[4] = {0};
    float maxv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float sumv[4] = {0}, wvv[4] = {0};
    if (q_valid) {
        const float* qp = q + (size_t)m * q_dim;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            qv[g] = __ldg(&((const float4*)(qp + (size_t)(h0 + g) * 128))[lane]);
        }
    }

    __shared__ __align__(16) int8_t s_k[TILE_KV][128];
    __shared__ __align__(16) uint8_t s_v[TILE_KV][64];
    __shared__ float s_ks[TILE_KV];
    __shared__ float s_vs[TILE_KV];

    for (int t0 = 0; t0 < max_seq_in_tile; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, max_seq_in_tile - t0);
        int r_k = tid >> 3;
        int c_k = tid & 7;
        if (r_k < tile_len) {
            const int4* kp = (const int4*)(k_cache_q8 + (size_t)(t0 + r_k) * kv_stride + (size_t)kv_h * 128);
            ((int4*)s_k[r_k])[c_k] = __ldg(&kp[c_k]);
        }
        if (tid < 128) {
            int r_v = tid >> 2;
            int c_v = tid & 3;
            if (r_v < tile_len) {
                const int4* vp = (const int4*)(v_cache_q4 + (size_t)(t0 + r_v) * v_stride + (size_t)kv_h * 64);
                ((int4*)s_v[r_v])[c_v] = __ldg(&vp[c_v]);
            }
        }
        if (tid < tile_len) {
            size_t si = (size_t)(t0 + tid) * num_kv_heads + (size_t)kv_h;
            s_ks[tid] = __ldg(&k_scales[si]);
            s_vs[tid] = __ldg(&v_scales[si]);
        }
        __syncthreads();

        if (q_valid && t0 < seq_len) {
            int r_end = min(tile_len, seq_len - t0);
            for (int r = 0; r < r_end; ++r) {
                char4 k4 = ((const char4*)s_k[r])[lane];
                float kx = (float)k4.x, ky = (float)k4.y, kz = (float)k4.z, kw = (float)k4.w;
                uint32_t pk = ((const uint32_t*)s_v[r])[v_lane] >> v_shift;
                float vx = (float)(pk & 0x0Fu);
                float vy = (float)((pk >> 8) & 0x0Fu);
                float vz = (float)((pk >> 16) & 0x0Fu);
                float vw = (float)((pk >> 24) & 0x0Fu);
                float ks_s = s_ks[r] * scale;
                float vs = s_vs[r];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float d = fmaf(qv[g].x, kx, fmaf(qv[g].y, ky, fmaf(qv[g].z, kz, qv[g].w * kw)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d += __shfl_xor_sync(0xffffffff, d, off);
                    }
                    float s = d * ks_s;
                    float nm = fmaxf(maxv[g], s);
                    float eo = (sumv[g] > 0.0f) ? __expf(maxv[g] - nm) : 0.0f;
                    float ec = __expf(s - nm);
                    float ev = ec * vs;
                    a0[g] = fmaf(ev, vx, a0[g] * eo);
                    a1[g] = fmaf(ev, vy, a1[g] * eo);
                    a2[g] = fmaf(ev, vz, a2[g] * eo);
                    a3[g] = fmaf(ev, vw, a3[g] * eo);
                    sumv[g] = fmaf(sumv[g], eo, ec);
                    wvv[g] = fmaf(wvv[g], eo, ev);
                    maxv[g] = nm;
                }
            }
        }
        __syncthreads();
    }
    if (q_valid) {
        float* op = out + (size_t)m * q_dim;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (sumv[g] > 0.0f) {
                float inv = 1.0f / sumv[g];
                float bias = 8.0f * wvv[g];
                ((float4*)(op + (size_t)(h0 + g) * 128))[lane] = make_float4(
                    (a0[g] - bias) * inv, (a1[g] - bias) * inv,
                    (a2[g] - bias) * inv, (a3[g] - bias) * inv
                );
            } else {
                ((float4*)(op + (size_t)(h0 + g) * 128))[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
}

// =============================================================================
// PR-A: Ampere+ (sm_80+) BF16 HMMA FlashAttention-2 Prefill (head_dim == 128)
// - Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (312 TFLOPS on A100)
// - 4 warps x 16 query rows = TILE_Q=64 sharing TILE_KV=32 in 17.75 KiB static SMEM
// - Zero cross-warp reduction; P stays in registers directly from Q@K^T to P@V
// - K8V4 int8/int4->bf16 is BIT-EXACT; k_scale & v_scale applied in FP32 outside MMA
// - Online softmax runs strictly in FP32 with tile-hoisted exp2f
// - sm_50 and sm_75 paths remain byte-unchanged via compile + runtime binaryVersion>=80
// =============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void oktin_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint32_t oktin_pack_f32x2_bf16(float a, float b) {
    __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}
#endif

template <bool IS_K8V4>
__global__ void kernel_gqa_attention_kv_hmma_fa2_hd128(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    float scale,
    int g_per_cta
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int HD = 128;
    constexpr int TILE_KV = 32;
    constexpr int WARPS = 4;
    constexpr int K_STRIDE = HD + 8;      // 136 bf16 = 272 B (16B aligned, avoids bank conflicts)
    constexpr int V_STRIDE = TILE_KV + 4; // 36 bf16 = 72 B (8B aligned)
    constexpr float LOG2E = 1.4426950408889634f;

    int kv_h = blockIdx.x;
    int kv_group = num_heads / num_kv_heads;
    int g_base = blockIdx.z * g_per_cta;
    int warps_per_head = WARPS / g_per_cta; // 4 (g=1), 2 (g=2), or 1 (g=4)
    int tile_q = warps_per_head * 16;       // 64, 32, or 16 query tokens / block
    int q_block_base = blockIdx.y * tile_q;
    if (kv_h >= num_kv_heads || q_block_base >= batch_m || g_base >= kv_group) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;    // 0..7
    int tid4 = lane & 3;    // 0..3

    int head_slot = warp_id / warps_per_head;
    int m_slot = warp_id - head_slot * warps_per_head;
    int g_local = g_base + head_slot;
    bool head_valid = (g_local < kv_group);
    int h = kv_h * kv_group + g_local;

    int m_warp_base = q_block_base + m_slot * 16;
    bool warp_active = head_valid && (m_warp_base < batch_m);
    int max_seq_in_block = start_pos + min(batch_m, q_block_base + tile_q);
    int q_dim = num_heads * HD;
    int kv_stride_k = num_kv_heads * HD;
    int kv_stride_v = IS_K8V4 ? (num_kv_heads * 64) : (num_kv_heads * HD);

    int row0 = m_warp_base + gid;
    int row1 = row0 + 8;
    bool valid0 = head_valid && (row0 < batch_m);
    bool valid1 = head_valid && (row1 < batch_m);
    int causal0 = start_pos + row0;
    int causal1 = start_pos + row1;
    float scale_log2 = scale * LOG2E;

    // Load Q[16][128] into BF16 HMMA A-fragments (8 k-tiles x 4 uint32_t)
    uint32_t q_frag[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int c0 = kt * 16 + tid4 * 2;
        int c2 = c0 + 8;
        float q00 = 0.0f, q01 = 0.0f, q02 = 0.0f, q03 = 0.0f;
        float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
        if (valid0) {
            const float* qp0 = q + (size_t)row0 * q_dim + (size_t)h * HD;
            float2 v0 = __ldg(reinterpret_cast<const float2*>(qp0 + c0));
            float2 v1 = __ldg(reinterpret_cast<const float2*>(qp0 + c2));
            q00 = v0.x * scale_log2; q01 = v0.y * scale_log2;
            q02 = v1.x * scale_log2; q03 = v1.y * scale_log2;
        }
        if (valid1) {
            const float* qp1 = q + (size_t)row1 * q_dim + (size_t)h * HD;
            float2 v0 = __ldg(reinterpret_cast<const float2*>(qp1 + c0));
            float2 v1 = __ldg(reinterpret_cast<const float2*>(qp1 + c2));
            q10 = v0.x * scale_log2; q11 = v0.y * scale_log2;
            q12 = v1.x * scale_log2; q13 = v1.y * scale_log2;
        }
        q_frag[kt][0] = oktin_pack_f32x2_bf16(q00, q01);
        q_frag[kt][1] = oktin_pack_f32x2_bf16(q10, q11);
        q_frag[kt][2] = oktin_pack_f32x2_bf16(q02, q03);
        q_frag[kt][3] = oktin_pack_f32x2_bf16(q12, q13);
    }

    // FP32 output accumulator [16][128] -> 16 n-tiles x 4 floats/thread
    float acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    // 18,176 B static SMEM (~17.75 KiB, keeps 2-3 CTAs/SM)
    __shared__ __align__(16) __nv_bfloat16 s_k[TILE_KV][K_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_vt[HD][V_STRIDE];
    __shared__ float s_ks[TILE_KV];
    __shared__ float s_vs[TILE_KV];

    auto load_k_tile = [&](int tile_t0, int tile_len) {
        if constexpr (IS_K8V4) {
            const int8_t* k_base = (const int8_t*)k_cache;
            for (int i = tid; i < TILE_KV * 32; i += 128) {
                int r = i >> 5;
                int c = (i & 31) << 2;
                if (r < tile_len) {
                    char4 kv = __ldg(reinterpret_cast<const char4*>(
                        k_base + (size_t)(tile_t0 + r) * kv_stride_k + (size_t)kv_h * HD + c));
                    s_k[r][c + 0] = __float2bfloat16_rn((float)kv.x);
                    s_k[r][c + 1] = __float2bfloat16_rn((float)kv.y);
                    s_k[r][c + 2] = __float2bfloat16_rn((float)kv.z);
                    s_k[r][c + 3] = __float2bfloat16_rn((float)kv.w);
                } else {
                    *reinterpret_cast<uint64_t*>(&s_k[r][c]) = 0ull;
                }
            }
            if (tid < TILE_KV) {
                if (tid < tile_len) {
                    size_t si = (size_t)(tile_t0 + tid) * num_kv_heads + (size_t)kv_h;
                    s_ks[tid] = __ldg(&k_scales[si]);
                } else {
                    s_ks[tid] = 0.0f;
                }
            }
        } else {
            // BF16 K: 32 rows * 16 uint4 (16B) = 512 uint4 / 128 threads = 4 cp.async/thread
            const __nv_bfloat16* k_base = (const __nv_bfloat16*)k_cache;
            for (int i = tid; i < TILE_KV * 16; i += 128) {
                int r = i >> 4;
                int c = (i & 15) << 3;
                if (r < tile_len) {
                    oktin_cp_async_u128(
                        &s_k[r][c],
                        k_base + (size_t)(tile_t0 + r) * kv_stride_k + (size_t)kv_h * HD + c
                    );
                } else {
                    *reinterpret_cast<uint4*>(&s_k[r][c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            oktin_cp_async_commit();
        }
    };

    auto load_v_tile = [&](int tile_t0, int tile_len) {
        if constexpr (IS_K8V4) {
            const uint8_t* v_base = (const uint8_t*)v_cache;
            for (int i = tid; i < TILE_KV * 16; i += 128) {
                int r = i >> 4;
                int b_off = (i & 15) << 2;
                if (r < tile_len) {
                    uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                        v_base + (size_t)(tile_t0 + r) * kv_stride_v + (size_t)kv_h * 64 + b_off));
                    #pragma unroll
                    for (int byte_i = 0; byte_i < 4; ++byte_i) {
                        uint32_t bv = (pk >> (byte_i * 8)) & 0xFFu;
                        int d_lo = b_off + byte_i;
                        s_vt[d_lo][r]      = __float2bfloat16_rn((float)(bv & 0x0Fu) - 8.0f);
                        s_vt[d_lo + 64][r] = __float2bfloat16_rn((float)(bv >> 4) - 8.0f);
                    }
                } else {
                    #pragma unroll
                    for (int byte_i = 0; byte_i < 4; ++byte_i) {
                        int d_lo = b_off + byte_i;
                        s_vt[d_lo][r]      = __float2bfloat16_rn(0.0f);
                        s_vt[d_lo + 64][r] = __float2bfloat16_rn(0.0f);
                    }
                }
            }
            if (tid < TILE_KV) {
                if (tid < tile_len) {
                    size_t si = (size_t)(tile_t0 + tid) * num_kv_heads + (size_t)kv_h;
                    s_vs[tid] = __ldg(&v_scales[si]);
                } else {
                    s_vs[tid] = 0.0f;
                }
            }
        } else {
            const __nv_bfloat16* v_base = (const __nv_bfloat16*)v_cache;
            for (int i = tid; i < TILE_KV * 32; i += 128) {
                int r = i >> 5;
                int c = (i & 31) << 2;
                if (r < tile_len) {
                    uint2 vv = __ldg(reinterpret_cast<const uint2*>(
                        v_base + (size_t)(tile_t0 + r) * kv_stride_v + (size_t)kv_h * HD + c));
                    const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
                    s_vt[c + 0][r] = vp[0];
                    s_vt[c + 1][r] = vp[1];
                    s_vt[c + 2][r] = vp[2];
                    s_vt[c + 3][r] = vp[3];
                } else {
                    __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
                    s_vt[c + 0][r] = z; s_vt[c + 1][r] = z;
                    s_vt[c + 2][r] = z; s_vt[c + 3][r] = z;
                }
            }
        }
    };

    // Prologue: load first K and V tile into single-buffered SMEM
    if (max_seq_in_block > 0) {
        int tile_len0 = min(TILE_KV, max_seq_in_block);
        load_k_tile(0, tile_len0);
        load_v_tile(0, tile_len0);
        if constexpr (!IS_K8V4) {
            oktin_cp_async_wait_group<0>();
        }
        __syncthreads();
    }

    for (int t0 = 0; t0 < max_seq_in_block; t0 += TILE_KV) {
        int tile_len = min(TILE_KV, max_seq_in_block - t0);
        int next_t0 = t0 + TILE_KV;
        bool has_next = (next_t0 < max_seq_in_block);
        bool compute_tile = warp_active && (t0 <= start_pos + min(batch_m - 1, m_warp_base + 15));

        uint32_t p_frag[2][4];
        float vs_max = 1.0f;

        if (compute_tile) {
            // 1) Q @ K^T -> s_tile[4][4] (16 x 32 in FP32)
            float s_tile[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                int kv_row = nt * 8 + gid;
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kv_row][kt * 16 + tid4 * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kv_row][kt * 16 + tid4 * 2 + 8]);
                    oktin_mma_m16n8k16_bf16(
                        c0, c1, c2, c3,
                        q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                        b0, b1,
                        c0, c1, c2, c3
                    );
                }
                s_tile[nt][0] = c0; s_tile[nt][1] = c1;
                s_tile[nt][2] = c2; s_tile[nt][3] = c3;
            }

            // 2) Apply FP32 k_scale (K8V4) + causal/tile-length mask + find row max
            float rm0 = -INFINITY, rm1 = -INFINITY;
            int tile_end_abs = t0 + tile_len;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int local0 = nt * 8 + tid4 * 2;
                int local1 = local0 + 1;
                int abs0 = t0 + local0;
                int abs1 = t0 + local1;
                if constexpr (IS_K8V4) {
                    float ks0 = s_ks[local0];
                    float ks1 = s_ks[local1];
                    s_tile[nt][0] *= ks0; s_tile[nt][2] *= ks0;
                    s_tile[nt][1] *= ks1; s_tile[nt][3] *= ks1;
                }
                if (!valid0 || abs0 >= tile_end_abs || abs0 > causal0) s_tile[nt][0] = -INFINITY;
                if (!valid0 || abs1 >= tile_end_abs || abs1 > causal0) s_tile[nt][1] = -INFINITY;
                if (!valid1 || abs0 >= tile_end_abs || abs0 > causal1) s_tile[nt][2] = -INFINITY;
                if (!valid1 || abs1 >= tile_end_abs || abs1 > causal1) s_tile[nt][3] = -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

            // 3) Tile-hoisted online softmax rescale (FP32)
            float nm0 = fmaxf(m0, rm0);
            float nm1 = fmaxf(m1, rm1);
            float alpha0 = (l0 > 0.0f && nm0 > -INFINITY) ? exp2f(m0 - nm0) : 0.0f;
            float alpha1 = (l1 > 0.0f && nm1 > -INFINITY) ? exp2f(m1 - nm1) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                acc[nt][0] *= alpha0; acc[nt][1] *= alpha0;
                acc[nt][2] *= alpha1; acc[nt][3] *= alpha1;
            }
            l0 *= alpha0;
            l1 *= alpha1;
            m0 = nm0;
            m1 = nm1;

            // Compute P = exp2(S - nm), accumulate l, and pack P * (vs / vs_max) into BF16 A-fragments
            float vs_inv = 1.0f;
            if constexpr (IS_K8V4) {
                vs_max = 0.0f;
                #pragma unroll
                for (int r = 0; r < TILE_KV; ++r) {
                    vs_max = fmaxf(vs_max, s_vs[r]);
                }
                vs_inv = (vs_max > 0.0f) ? (1.0f / vs_max) : 0.0f;
            }

            float lp0 = 0.0f, lp1 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int nt = kt * 2 + sub;
                    float p0 = (s_tile[nt][0] > -INFINITY) ? exp2f(s_tile[nt][0] - nm0) : 0.0f;
                    float p1 = (s_tile[nt][1] > -INFINITY) ? exp2f(s_tile[nt][1] - nm0) : 0.0f;
                    float p2 = (s_tile[nt][2] > -INFINITY) ? exp2f(s_tile[nt][2] - nm1) : 0.0f;
                    float p3 = (s_tile[nt][3] > -INFINITY) ? exp2f(s_tile[nt][3] - nm1) : 0.0f;
                    lp0 += p0 + p1;
                    lp1 += p2 + p3;
                    if constexpr (IS_K8V4) {
                        int local0 = nt * 8 + tid4 * 2;
                        float sv0 = s_vs[local0] * vs_inv;
                        float sv1 = s_vs[local0 + 1] * vs_inv;
                        p0 *= sv0; p2 *= sv0;
                        p1 *= sv1; p3 *= sv1;
                    }
                    p_frag[kt][sub * 2 + 0] = oktin_pack_f32x2_bf16(p0, p1);
                    p_frag[kt][sub * 2 + 1] = oktin_pack_f32x2_bf16(p2, p3);
                }
            }
            lp0 += __shfl_xor_sync(0xffffffff, lp0, 1);
            lp0 += __shfl_xor_sync(0xffffffff, lp0, 2);
            lp1 += __shfl_xor_sync(0xffffffff, lp1, 1);
            lp1 += __shfl_xor_sync(0xffffffff, lp1, 2);
            l0 += lp0;
            l1 += lp1;
        }

        // All warps finished reading s_k / s_ks: overlap K_next staging with P @ V_curr.
        __syncthreads();
        if (has_next) {
            int next_len = min(TILE_KV, max_seq_in_block - next_t0);
            load_k_tile(next_t0, next_len);
        }

        if (compute_tile) {
            // 4) P @ V -> accumulate into FP32 acc[16][4] (scale by vs_max outside MMA for K8V4)
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int d = nt * 8 + gid;
                if constexpr (IS_K8V4) {
                    float pv0 = 0.0f, pv1 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
                    #pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_vt[d][kt * 16 + tid4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_vt[d][kt * 16 + tid4 * 2 + 8]);
                        oktin_mma_m16n8k16_bf16(
                            pv0, pv1, pv2, pv3,
                            p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                            b0, b1,
                            pv0, pv1, pv2, pv3
                        );
                    }
                    acc[nt][0] = fmaf(vs_max, pv0, acc[nt][0]);
                    acc[nt][1] = fmaf(vs_max, pv1, acc[nt][1]);
                    acc[nt][2] = fmaf(vs_max, pv2, acc[nt][2]);
                    acc[nt][3] = fmaf(vs_max, pv3, acc[nt][3]);
                } else {
                    #pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_vt[d][kt * 16 + tid4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_vt[d][kt * 16 + tid4 * 2 + 8]);
                        oktin_mma_m16n8k16_bf16(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                            b0, b1,
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                        );
                    }
                }
            }
        }

        // All warps finished reading s_vt / s_vs: stage V_next and sync K_next before next tile.
        __syncthreads();
        if (has_next) {
            int next_len = min(TILE_KV, max_seq_in_block - next_t0);
            load_v_tile(next_t0, next_len);
            if constexpr (!IS_K8V4) {
                oktin_cp_async_wait_group<0>();
            }
            __syncthreads();
        }
    }

    if (warp_active) {
        if (valid0) {
            float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* op0 = out + (size_t)row0 * q_dim + (size_t)h * HD;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(op0 + nt * 8 + tid4 * 2) =
                    make_float2(acc[nt][0] * inv0, acc[nt][1] * inv0);
            }
        }
        if (valid1) {
            float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            float* op1 = out + (size_t)row1 * q_dim + (size_t)h * HD;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2*>(op1 + nt * 8 + tid4 * 2) =
                    make_float2(acc[nt][2] * inv1, acc[nt][3] * inv1);
            }
        }
    }
#endif
}

template <bool IS_K8V4>
static bool oktin_hmma_fa2_available() {
    static std::atomic<int> state[16]{}; // 0=unchecked, 1=unavailable, 2=available
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void)cudaGetLastError();
        return false;
    }
    int s = state[dev].load(std::memory_order_acquire);
    if (s != 0) return s == 2;
    const char* disable_fa2 = std::getenv("OKTIN_CUDA_DISABLE_HMMA_FA2");
    if (disable_fa2 != nullptr && disable_fa2[0] == '1' && disable_fa2[1] == '\0') {
        state[dev].store(1, std::memory_order_release);
        return false;
    }
    int maj = 0, min = 0;
    bool ok = false;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
        && cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess
        && (maj * 10 + min) >= 80) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, kernel_gqa_attention_kv_hmma_fa2_hd128<IS_K8V4>) == cudaSuccess) {
            ok = (attr.binaryVersion >= 80 && attr.ptxVersion >= 80);
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    state[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

extern "C" {

__global__ void kernel_gqa_attention_kv_k8v4_batch(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q4,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int batch_m,
    int start_pos,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    constexpr int NUM_WARPS = 8;
    constexpr int MAX_ITEMS = 8;
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= num_heads || m >= batch_m) return;

    int seq_len = start_pos + m + 1;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int half = head_dim >> 1;
    int kv_group = num_heads / num_kv_heads;
    int kv_h = h / (kv_group > 0 ? kv_group : 1);
    int q_dim = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;
    int v_stride = num_kv_heads * half;
    const float* q_head = q + (size_t)m * q_dim + (size_t)h * head_dim;

    float q_reg[MAX_ITEMS];
    float acc[MAX_ITEMS];
    int n_items = 0;
    for (int d = lane; d < head_dim; d += 32) {
        q_reg[n_items] = __ldg(&q_head[d]);
        acc[n_items] = 0.0f;
        n_items++;
    }

    float max_w = -1e30f;
    float sum_w = 0.0f;
    for (int t = warp_id; t < seq_len; t += NUM_WARPS) {
        const int8_t* k_head = k_cache_q8 + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        const uint8_t* v_head = v_cache_q4 + (size_t)t * v_stride + (size_t)kv_h * half;
        size_t s_idx = (size_t)t * num_kv_heads + (size_t)kv_h;
        float ks = __ldg(&k_scales[s_idx]);
        float vs = __ldg(&v_scales[s_idx]);

        float dot = 0.0f;
        for (int i = 0; i < n_items; ++i) {
            dot = fmaf(q_reg[i], (float)__ldg(&k_head[lane + i * 32]), dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * (ks * scale);
        float new_max = fmaxf(max_w, score);
        float exp_old = (sum_w > 0.0f) ? __expf(max_w - new_max) : 0.0f;
        float exp_cur = __expf(score - new_max);
        oktin_k8v4_v_accum(v_head, acc, n_items, head_dim, half, lane, exp_cur * vs, exp_old);
        sum_w = fmaf(sum_w, exp_old, exp_cur);
        max_w = new_max;
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_acc[NUM_WARPS][256];
    if (lane == 0) {
        s_max[warp_id] = max_w;
        s_sum[warp_id] = sum_w;
    }
    for (int i = 0; i < n_items; ++i) {
        s_acc[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_max = -1e30f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f && s_max[w] > g_max) g_max = s_max[w];
        }
        float g_sum = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_sum[w] > 0.0f) {
                float alpha = __expf(s_max[w] - g_max);
                g_sum += s_sum[w] * alpha;
                g_acc += s_acc[w][tid] * alpha;
            }
        }
        out[(size_t)m * q_dim + (size_t)h * head_dim + tid] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    }
}

int oktin_gqa_attention_kv_k8v4_batch(
    const float* d_q,
    const int8_t* d_k_cache_q8,
    const uint8_t* d_v_cache_q4,
    const float* d_k_scales,
    const float* d_v_scales,
    float* d_out,
    int batch_m, int start_pos,
    int num_heads, int num_kv_heads, int head_dim, float scale
) {
    if (batch_m <= 0) return 0;
    if (!d_q || !d_k_cache_q8 || !d_v_cache_q4 || !d_k_scales || !d_v_scales || !d_out) return -1;
    if (start_pos < 0 || start_pos > INT_MAX - batch_m) return -1;
    if (head_dim <= 0 || head_dim > 256 || (head_dim & 1) != 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) return -1;
    dim3 grid(num_heads, batch_m);
    bool flash_aligned = (head_dim == 128) &&
        (((uintptr_t)d_q & 15u) == 0) &&
        (((uintptr_t)d_k_cache_q8 & 15u) == 0) &&
        (((uintptr_t)d_v_cache_q4 & 15u) == 0) &&
        (((uintptr_t)d_out & 15u) == 0);
    if (flash_aligned && batch_m >= 16 && oktin_hmma_fa2_available<true>()) {
        dim3 fgrid;
        int g_per_cta = 1;
        if (!oktin_hmma_fa2_grid(batch_m, num_heads, num_kv_heads, fgrid, g_per_cta)) return -1;
        kernel_gqa_attention_kv_hmma_fa2_hd128<true><<<fgrid, 128, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out, batch_m, start_pos, num_heads, num_kv_heads, scale, g_per_cta
        );
    } else if (flash_aligned && batch_m >= 2) {
        int q_tiles = (int)(((unsigned int)batch_m + 7u) >> 3);
        if (q_tiles > 65535) return -1;
        if ((num_heads / num_kv_heads) == 4) {
            dim3 fgrid(num_kv_heads, q_tiles);
            kernel_gqa_attention_kv_k8v4_flash_hd128_gqa4_batch<<<fgrid, 256, 0, decode_stream()>>>(
                d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
                d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
            );
        } else if ((num_heads / num_kv_heads) == 2) {
            dim3 fgrid(num_kv_heads, q_tiles);
            kernel_gqa_attention_kv_k8v4_flash_hd128_batch<true><<<fgrid, 256, 0, decode_stream()>>>(
                d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
                d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
            );
        } else {
            dim3 fgrid(num_heads, q_tiles);
            kernel_gqa_attention_kv_k8v4_flash_hd128_batch<false><<<fgrid, 256, 0, decode_stream()>>>(
                d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
                d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
            );
        }
    } else if (batch_m > 65535) {
        return -1;
    } else if (head_dim == 128 && oktin_hd128_vec_aligned(d_q, d_k_cache_q8, d_v_cache_q4)) {
        kernel_gqa_attention_kv_hd128_batch_impl<true><<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out, batch_m, start_pos, num_heads, num_kv_heads, scale
        );
    } else {
        kernel_gqa_attention_kv_k8v4_batch<<<grid, 256, 0, decode_stream()>>>(
            d_q, d_k_cache_q8, d_v_cache_q4, d_k_scales, d_v_scales,
            d_out, batch_m, start_pos, num_heads, num_kv_heads, head_dim, scale
        );
    }
    return (int)cudaGetLastError();
}

// ============================================================================
// Oktin v0.1.2 Flagship Kernels (REM-07):
//   - SM version & Hopper sm_90+ TMA/WGMMA capability probe
//   - L2 persistence window pinning & clean reset
//   - Branchless IEEE-754 mantissa magic INT4 -> BF16 unpack
//   - Fast-TurboQuant FWHT + Rademacher sign-flip rotation kernel
// ============================================================================

int oktin_cuda_sm_version(int* out_major, int* out_minor) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int major = 0, minor = 0;
    err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) return (int)err;
    err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (err != cudaSuccess) return (int)err;
    if (out_major) *out_major = major;
    if (out_minor) *out_minor = minor;
    return 0;
}

int oktin_cuda_supports_tma_wgmma(void) {
    int major = 0, minor = 0;
    if (oktin_cuda_sm_version(&major, &minor) != 0) return 0;
    return (major >= 9) ? 1 : 0;
}

int oktin_cuda_l2_pin_window(void* d_ptr, size_t bytes, float hit_ratio) {
    if (!d_ptr || bytes == 0) return -1;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int max_persist = 0;
    err = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (err != cudaSuccess || max_persist <= 0) {
        return 0; // Unsupported on pre-Ampere GPUs; graceful no-op.
    }
    size_t clamped = bytes > (size_t)max_persist ? (size_t)max_persist : bytes;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped);
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr = d_ptr;
    attr.accessPolicyWindow.num_bytes = clamped;
    attr.accessPolicyWindow.hitRatio = hit_ratio < 0.0f ? 0.0f : (hit_ratio > 1.0f ? 1.0f : hit_ratio);
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    return (int)cudaStreamSetAttribute(decode_stream(), cudaStreamAttributeAccessPolicyWindow, &attr);
}

int oktin_cuda_l2_reset_window(void) {
    int dev = 0;
    int max_persist = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (max_persist <= 0) {
        return 0; // Unsupported on pre-Ampere GPUs (sm_61, sm_75); graceful no-op.
    }
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(decode_stream(), cudaStreamAttributeAccessPolicyWindow, &attr);
    return (int)cudaCtxResetPersistingL2Cache();
}

__global__ void kernel_q4_unpack_magic_bf16(
    const uint8_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t total_pairs
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    uint8_t byte = __ldg(&packed[idx]);
    size_t group_idx = idx >> 5; // 32 bytes = 64 nibbles per group
    float sc = oktin_bf16_to_f32(__ldg(&scales_bf16[group_idx]));
    float q0 = (float)((int)(byte & 0x0F) - 8) * sc;
    float q1 = (float)((int)((byte >> 4) & 0x0F) - 8) * sc;
    out_bf16[idx * 2]     = oktin_f32_to_bf16(q0);
    out_bf16[idx * 2 + 1] = oktin_f32_to_bf16(q1);
}

int oktin_q4_unpack_magic_bf16(
    const uint8_t* d_packed,
    const void* d_scales_bf16,
    void* d_out_bf16,
    int rows,
    int cols
) {
    if (!d_packed || !d_scales_bf16 || !d_out_bf16 || rows <= 0 || cols <= 0 || (cols & 63) != 0) {
        return -1;
    }
    size_t total_pairs = ((size_t)rows * (size_t)cols) >> 1;
    int threads = 256;
    size_t blocks = (total_pairs + (size_t)threads - 1) / (size_t)threads;
    kernel_q4_unpack_magic_bf16<<<(unsigned int)blocks, threads, 0, decode_stream()>>>(
        d_packed,
        (const __nv_bfloat16*)d_scales_bf16,
        (__nv_bfloat16*)d_out_bf16,
        total_pairs
    );
    return (int)cudaGetLastError();
}

// 16-entry symmetric Gaussian Lloyd-Max centroids matching kv_turbo::LLOYD_MAX_4BIT (64 B).
__device__ __constant__ float OKTIN_LLOYD_MAX_4BIT[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// Factored H32 Walsh-Hadamard transform (had_4 in-register x had_8 warp shuffle).
// Uses 12 butterfly shuffles per 32-element tile (down from 40 for naive H32).
__device__ __forceinline__ float oktin_hadamard_h32_factored_lane(float v, int lane) {
    // Stage 1: 4-point butterfly (xor 1, 2)
    float t1 = __shfl_xor_sync(0xffffffffu, v, 1);
    v = (lane & 1) ? (t1 - v) : (v + t1);
    float t2 = __shfl_xor_sync(0xffffffffu, v, 2);
    v = (lane & 2) ? (t2 - v) : (v + t2);
    // Stage 2: 8-point butterfly across groups of 4 (xor 4, 8, 16)
    float t4 = __shfl_xor_sync(0xffffffffu, v, 4);
    v = (lane & 4) ? (t4 - v) : (v + t4);
    float t8 = __shfl_xor_sync(0xffffffffu, v, 8);
    v = (lane & 8) ? (t8 - v) : (v + t8);
    float t16 = __shfl_xor_sync(0xffffffffu, v, 16);
    v = (lane & 16) ? (t16 - v) : (v + t16);
    return v * 0.1767766953f; // 1 / sqrt(32)
}

#ifdef OKTIN_ENABLE_TURBO_BLOCK32
// Zero-straddle TurboBlock32 dot product matching crates/oktin-core/src/kv_turbo.rs.
__device__ __forceinline__ float oktin_turbo_block32_dot_warp(
    const uint32_t q4_plane[4],
    float scale,
    float q_lane,
    int lane
) {
    uint32_t word = q4_plane[lane >> 3];
    uint32_t idx = (word >> ((lane & 7) * 4)) & 0x0Fu;
    float acc = q_lane * OKTIN_LLOYD_MAX_4BIT[idx];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    return acc * scale;
}

// 24-byte tile matching Rust `oktin_core::kv_turbo::TurboBlock32`.
struct OktinTurboBlock32 {
    uint32_t q4_plane[4];
    uint32_t qjl_sign;
    uint16_t scale_fp16;
    uint16_t qjl_norm_fp16;
};

__device__ __forceinline__ float oktin_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        int e = 127 - 14;
        while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
        return __uint_as_float(sign | ((uint32_t)e << 23) | ((mant & 0x03FFu) << 13));
    }
    if (exp == 31u) return mant == 0u ? __uint_as_float(sign | 0x7F800000u) : 0.0f;
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Fused TurboBlock32 dequant GQA attention kernel (head_dim == 32, online softmax P-027).
__global__ void kernel_gqa_attention_kv_turbo_block32(
    const float* __restrict__ q_rot,
    const OktinTurboBlock32* __restrict__ k_blocks,
    const OktinTurboBlock32* __restrict__ v_blocks,
    float* __restrict__ out,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    float scale
) {
    int h = blockIdx.x;
    int lane = threadIdx.x;
    if (h >= num_heads || lane >= 32) return;
    int kv_h = (h * num_kv_heads) / num_heads;
    float q_lane = __ldg(&q_rot[(size_t)h * 32 + lane]);
    float acc = 0.0f;
    float max_s = -1e30f;
    float sum_e = 0.0f;
    for (int p = 0; p < seq_len; ++p) {
        size_t idx = (size_t)p * num_kv_heads + kv_h;
        const OktinTurboBlock32& kb = k_blocks[idx];
        float ks = oktin_f16_bits_to_f32(kb.scale_fp16);
        float score = oktin_turbo_block32_dot_warp(kb.q4_plane, ks, q_lane, lane) * scale;
        float new_max = fmaxf(max_s, score);
        float corr = (sum_e > 0.0f) ? __expf(max_s - new_max) : 0.0f;
        float w = __expf(score - new_max);
        const OktinTurboBlock32& vb = v_blocks[idx];
        float vs = oktin_f16_bits_to_f32(vb.scale_fp16);
        uint32_t v_word = vb.q4_plane[lane >> 3];
        uint32_t v_idx = (v_word >> ((lane & 7) * 4)) & 0x0Fu;
        float v_val = OKTIN_LLOYD_MAX_4BIT[v_idx] * vs;
        acc = fmaf(w, v_val, acc * corr);
        sum_e = fmaf(sum_e, corr, w);
        max_s = new_max;
    }
    out[(size_t)h * 32 + lane] = (sum_e > 0.0f) ? (acc / sum_e) : 0.0f;
}

extern "C" int oktin_gqa_attention_kv_turbo_block32(
    const float* d_q_rot,
    const void* d_k_blocks,
    const void* d_v_blocks,
    float* d_out,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    float scale
) {
    if (!d_q_rot || !d_k_blocks || !d_v_blocks || !d_out) return (int)cudaErrorInvalidValue;
    if (seq_len <= 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    kernel_gqa_attention_kv_turbo_block32<<<num_heads, 32, 0, decode_stream()>>>(
        d_q_rot,
        (const OktinTurboBlock32*)d_k_blocks,
        (const OktinTurboBlock32*)d_v_blocks,
        d_out,
        seq_len,
        num_heads,
        num_kv_heads,
        scale
    );
    return (int)cudaGetLastError();
}
#endif // OKTIN_ENABLE_TURBO_BLOCK32

__global__ void kernel_turbo_fwht_rotate_f32(
    float* __restrict__ vec,
    int head_dim,
    uint64_t seed
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= head_dim || (head_dim & (head_dim - 1)) != 0 || head_dim > 256) return;
    float* vh = vec + (size_t)h * head_dim;
    // Deterministic Rademacher sign flip (+/-1)
    uint64_t x = seed ^ ((uint64_t)tid * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    float sign = (x & 1ULL) ? -1.0f : 1.0f;
    if (head_dim == 32) {
        vh[tid] = oktin_hadamard_h32_factored_lane(vh[tid] * sign, tid);
        return;
    }
    __shared__ float s_buf[256];
    s_buf[tid] = vh[tid] * sign;
    __syncthreads();
    for (int len = 1; len < head_dim; len <<= 1) {
        if ((tid & len) == 0) {
            float a = s_buf[tid];
            float b = s_buf[tid + len];
            s_buf[tid] = a + b;
            s_buf[tid + len] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt = rsqrtf((float)head_dim);
    vh[tid] = s_buf[tid] * inv_sqrt;
}

int oktin_turbo_fwht_rotate_f32(
    float* d_vec,
    int num_heads,
    int head_dim,
    uint64_t seed
) {
    if (!d_vec || num_heads <= 0 || head_dim <= 0 || head_dim > 256 || (head_dim & (head_dim - 1)) != 0) {
        return -1;
    }
    kernel_turbo_fwht_rotate_f32<<<num_heads, head_dim, 0, decode_stream()>>>(d_vec, head_dim, seed);
    return (int)cudaGetLastError();
}

// ============================================================================
// Gemma 2/3 elementwise kernels (GeGLU, embedding scale, logit softcap)
// ============================================================================

__global__ void kernel_geglu_tanh_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    const float k = 0.7978845608f; // sqrt(2 / pi)
    float inner = k * (g + 0.044715f * g * g * g);
    float gelu = 0.5f * g * (1.0f + tanhf(inner));
    out[idx] = gelu * up[idx];
}

int oktin_geglu_tanh_mul(const float* d_gate, const float* d_up, float* d_out, int n) {
    if (n <= 0) return 0;
    if (!d_gate || !d_up || !d_out) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_geglu_tanh_mul<<<blocks, threads, 0, decode_stream()>>>(d_gate, d_up, d_out, n);
    return (int)cudaGetLastError();
}

__global__ void kernel_scale_inplace_f32(float* __restrict__ x, float scale, int n) {
    int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    x[idx] *= scale;
}

int oktin_scale_inplace_f32(float* d_x, float scale, int n) {
    if (n <= 0) return 0;
    if (!d_x) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_scale_inplace_f32<<<blocks, threads, 0, decode_stream()>>>(d_x, scale, n);
    return (int)cudaGetLastError();
}

__global__ void kernel_logit_softcap_f32(float* __restrict__ logits, float cap, int n) {
    int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    logits[idx] = cap * tanhf(logits[idx] / cap);
}

int oktin_logit_softcap_f32(float* d_logits, float cap, int n) {
    if (n <= 0 || cap <= 0.0f) return 0;
    if (!d_logits) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    kernel_logit_softcap_f32<<<blocks, threads, 0, decode_stream()>>>(d_logits, cap, n);
    return (int)cudaGetLastError();
}

// ============================================================================
// Multi-GPU zero-NCCL device management, P2P & pinned host staging helpers
// ============================================================================

int oktin_cuda_set_device(int dev) {
    return (int)cudaSetDevice(dev);
}

int oktin_cuda_get_device(int* dev) {
    if (!dev) return (int)cudaErrorInvalidValue;
    return (int)cudaGetDevice(dev);
}

int oktin_cuda_mem_info_device(int dev, size_t* free_b, size_t* total_b) {
    if (!free_b || !total_b) return (int)cudaErrorInvalidValue;
    int prev = 0;
    cudaGetDevice(&prev);
    cudaError_t rc = cudaSetDevice(dev);
    if (rc != cudaSuccess) return (int)rc;
    rc = cudaMemGetInfo(free_b, total_b);
    cudaSetDevice(prev);
    return (int)rc;
}

} // extern "C"

// =============================================================================
// Bit-exact IEEE-754 BF16 -> Q4_G64 GPU quantizer (sm_60+)
// - Uses strict __fdiv_rn (no __fdividef / rcp.approx) and roundf (half-away)
// - Sanitizes NaN/Inf/subnormal/zero-group inputs deterministically
// =============================================================================

__global__ void kernel_quantize_bf16_to_q4_g64_ieee(
    const __nv_bfloat16* __restrict__ in_bf16,
    uint8_t* __restrict__ out_q4,
    __nv_bfloat16* __restrict__ out_scales,
    size_t total_groups
) {
    for (size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         g < total_groups;
         g += (size_t)gridDim.x * blockDim.x) {
        const __nv_bfloat16* src = in_bf16 + g * 64;
        float vals[64];
        float amax = 0.0f;
        bool has_nonzero_finite = false;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            uint16_t raw = *reinterpret_cast<const uint16_t*>(&src[i]);
            uint16_t abs_raw = raw & 0x7FFFu;
            float v = 0.0f;
            if (abs_raw < 0x7F80u) {
                if (abs_raw != 0u) {
                    has_nonzero_finite = true;
                }
                v = oktin_bf16_to_f32(src[i]);
            }
            vals[i] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }

        // Match CPU oktin-quant (quantize_group64_scalar/avx2):
        // round-half-away-from-zero (roundf), raw_scale=1.0 only for true all-zero groups
        // (subnormal-only groups use 1e-30f floor even under --use_fast_math / -ftz=true).
        float scale = has_nonzero_finite ? fmaxf(__fdiv_rn(amax, 7.0f), 1e-30f) : 1.0f;
        out_scales[g] = oktin_f32_to_bf16(scale);
        float eff_scale = fmaxf(oktin_bf16_to_f32(out_scales[g]), 1e-30f);
        float inv = __fdiv_rn(1.0f, eff_scale);

        uint8_t* dst = out_q4 + g * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float q0 = roundf(vals[i * 2] * inv);
            float q1 = roundf(vals[i * 2 + 1] * inv);
            int i0 = (int)fmaxf(-8.0f, fminf(7.0f, q0)) + 8;
            int i1 = (int)fmaxf(-8.0f, fminf(7.0f, q1)) + 8;
            dst[i] = (uint8_t)((i0 & 0x0F) | ((i1 & 0x0F) << 4));
        }
    }
}

extern "C" {

int oktin_quantize_bf16_to_q4_g64_ieee(
    const void* d_in_bf16,
    uint8_t* d_out_q4,
    void* d_out_scales_bf16,
    size_t total_groups
) {
    if (total_groups == 0) return 0;
    if (!d_in_bf16 || !d_out_q4 || !d_out_scales_bf16) return (int)cudaErrorInvalidValue;
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return (int)cudaErrorInvalidDevice;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 6) {
        return (int)cudaErrorNotSupported;
    }
    const size_t threads = 128;
    const size_t needed = (total_groups / threads) + ((total_groups % threads) != 0 ? 1u : 0u);
    const unsigned int blocks = (unsigned int)(needed < 65535u ? needed : 65535u);
    // Launch on default stream (0) to strictly serialize with oktin_cuda_memcpy_h2d / d2h
    // without racing non-blocking decode_stream() or stalling PinnedH2DUploader's stream.
    kernel_quantize_bf16_to_q4_g64_ieee<<<blocks, (unsigned int)threads, 0, 0>>>(
        (const __nv_bfloat16*)d_in_bf16,
        d_out_q4,
        (__nv_bfloat16*)d_out_scales_bf16,
        total_groups
    );
    return (int)cudaGetLastError();
}

int oktin_cuda_device_props(int dev, char* name_buf, size_t name_len, int* major, int* minor) {
    cudaDeviceProp prop;
    cudaError_t rc = cudaGetDeviceProperties(&prop, dev);
    if (rc != cudaSuccess) return (int)rc;
    if (name_buf && name_len > 0) {
        strncpy(name_buf, prop.name, name_len - 1);
        name_buf[name_len - 1] = '\0';
    }
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    return 0;
}

int oktin_cuda_can_access_peer(int dev, int peer, int* can_access) {
    if (!can_access) return (int)cudaErrorInvalidValue;
    return (int)cudaDeviceCanAccessPeer(can_access, dev, peer);
}

int oktin_cuda_enable_peer_access(int peer) {
    cudaError_t rc = cudaDeviceEnablePeerAccess(peer, 0);
    if (rc == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return 0;
    }
    return (int)rc;
}

int oktin_cuda_memcpy_peer_async(
    void* dst,
    int dst_dev,
    const void* src,
    int src_dev,
    size_t bytes,
    void* stream
) {
    return (int)cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, (cudaStream_t)stream);
}

int oktin_cuda_event_create(void** out_event) {
    if (!out_event) return (int)cudaErrorInvalidValue;
    cudaEvent_t ev = nullptr;
    cudaError_t rc = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (rc == cudaSuccess) *out_event = (void*)ev;
    return (int)rc;
}

int oktin_cuda_event_record(void* event, void* stream) {
    return (int)cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream);
}

int oktin_cuda_event_sync(void* event) {
    if (!event) return 0;
    return (int)cudaEventSynchronize((cudaEvent_t)event);
}

int oktin_cuda_stream_wait_event(void* stream, void* event) {
    return (int)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0);
}

int oktin_cuda_event_destroy(void* event) {
    if (!event) return 0;
    return (int)cudaEventDestroy((cudaEvent_t)event);
}

int oktin_cuda_malloc_host(void** out_ptr, size_t bytes) {
    if (!out_ptr) return (int)cudaErrorInvalidValue;
    return (int)cudaMallocHost(out_ptr, bytes);
}

int oktin_cuda_free_host(void* ptr) {
    if (!ptr) return 0;
    return (int)cudaFreeHost(ptr);
}

// ============================================================================
// Gated DeltaNet (Linear Attention) constant-state recurrent CUDA kernels
// ============================================================================

__global__ void oktin_causal_conv1d_silu_f32(
    const float* __restrict__ input,
    float* __restrict__ conv_state,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int conv_dim,
    int kernel_size,
    float* __restrict__ out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim || kernel_size <= 0) return;

    int hist = kernel_size - 1;
    const float* w_row = weight + (size_t)c * kernel_size;
    float x_c = input[c];
    float acc = bias ? bias[c] : 0.0f;

    if (hist > 0 && conv_state != nullptr) {
        float* st = conv_state + (size_t)c * hist;
        for (int k = 0; k < hist; ++k) {
            acc += st[k] * w_row[k];
        }
        for (int k = 0; k < hist - 1; ++k) {
            st[k] = st[k + 1];
        }
        st[hist - 1] = x_c;
    }

    acc += x_c * w_row[hist];
    out[c] = isfinite(acc) ? (acc / (1.0f + expf(-acc))) : 0.0f;
}

int oktin_launch_causal_conv1d_silu_f32(
    const float* d_input,
    float* d_conv_state,
    const float* d_weight,
    const float* d_bias,
    int conv_dim,
    int kernel_size,
    float* d_out
) {
    if (conv_dim <= 0 || kernel_size <= 0 || !d_input || !d_weight || !d_out) {
        return (int)cudaErrorInvalidValue;
    }
    if (kernel_size > 1 && !d_conv_state) {
        return (int)cudaErrorInvalidValue;
    }
    int threads = 256;
    int blocks = (int)(((size_t)conv_dim + threads - 1) / threads);
    oktin_causal_conv1d_silu_f32<<<blocks, threads, 0, decode_stream()>>>(
        d_input, d_conv_state, d_weight, d_bias, conv_dim, kernel_size, d_out
    );
    return (int)cudaGetLastError();
}

__global__ void oktin_deltanet_recurrent_step_f32(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int num_heads,
    int head_dim,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    int h = blockIdx.x;
    if (h >= num_heads || head_dim <= 0) return;

    float* q_s = smem;
    float* k_s = smem + head_dim;
    float* red = smem + 2 * head_dim;

    int tid = threadIdx.x;
    size_t off = (size_t)h * head_dim;

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float qv = q[off + d];
        float kv = k[off + d];
        q_s[d] = qv;
        k_s[d] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }

    red[tid] = q_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float q_inv = rsqrtf(red[0] + 1e-6f) / sqrtf((float)head_dim);
    __syncthreads();

    red[tid] = k_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float k_inv = rsqrtf(red[0] + 1e-6f);
    __syncthreads();

    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_s[d] *= q_inv;
        k_s[d] *= k_inv;
    }
    __syncthreads();

    // NaN-safe decay and gate computation matching linear_attn.rs
    float a_exp = expf(a_log[h]);
    float x_sp = a_raw[h] + dt_bias[h];
    float sp = (x_sp > 20.0f) ? x_sp : log1pf(expf(x_sp));
    float alpha = 0.0f;
    if (isfinite(a_exp) && isfinite(sp)) {
        float g = -a_exp * sp;
        if (isfinite(g)) {
            float e = expf(g);
            if (isfinite(e)) {
                alpha = fminf(fmaxf(e, 0.0f), 1.0f);
            }
        }
    }
    float beta_raw = 1.0f / (1.0f + expf(-b_raw[h]));
    float beta = isfinite(beta_raw) ? beta_raw : 0.0f;

    float* mat = state + (size_t)h * head_dim * head_dim;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float* row = mat + (size_t)i * head_dim;
        float dot = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            dot += row[j] * k_s[j];
        }
        float delta_i = beta * (v[off + i] - dot * alpha);
        float o_acc = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            float updated = row[j] * alpha + delta_i * k_s[j];
            row[j] = updated;
            o_acc += updated * q_s[j];
        }
        out[off + i] = o_acc;
    }
}

int oktin_launch_deltanet_recurrent_step_f32(
    float* d_state,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_a_raw,
    const float* d_b_raw,
    const float* d_a_log,
    const float* d_dt_bias,
    int num_heads,
    int head_dim,
    float* d_out
) {
    if (num_heads <= 0 || head_dim <= 0 || !d_state || !d_q || !d_k || !d_v ||
        !d_a_raw || !d_b_raw || !d_a_log || !d_dt_bias || !d_out) {
        return (int)cudaErrorInvalidValue;
    }
    int threads = 256;
    while (threads > head_dim && threads > 32) threads >>= 1;
    size_t smem_bytes = ((size_t)2 * head_dim + threads) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        return (int)cudaErrorInvalidValue;
    }
    oktin_deltanet_recurrent_step_f32<<<num_heads, threads, smem_bytes, decode_stream()>>>(
        d_state, d_q, d_k, d_v, d_a_raw, d_b_raw, d_a_log, d_dt_bias,
        num_heads, head_dim, d_out
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// Paged KV cache. Each row has an independent logical position and physical write
// slot. Rows belonging to one sequence share a block table, but causal visibility
// ends at that row's own position, including during mixed prefill/decode batches.
__global__ void kernel_rope_kv_append_paged(
    float* q, float* k, const float* v, void* k_cache, void* v_cache,
    float* k_scales, float* v_scales, const float* inv_freq,
    const int* positions, const int* slots, int rows, int num_heads,
    int num_kv_heads, int head_dim, int rotary_dim,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    float rms_eps, int mode
) {
    __shared__ float s_norm[8], s_max_k[8], s_max_v[8];
    const int b = blockIdx.x, row = blockIdx.y, idx = threadIdx.x;
    const int half = head_dim / 2;
    if (row >= rows || idx >= half) return;
    const int rhalf = (rotary_dim > 0 && rotary_dim < head_dim) ? rotary_dim / 2 : half;
    int i0, i1;
    float sn = 0.0f, cs = 1.0f;
    if (idx < rhalf) {
        i0 = idx; i1 = idx + rhalf;
        __sincosf((float)positions[row] * __ldg(&inv_freq[idx]), &sn, &cs);
    } else {
        i0 = 2 * rhalf + idx - rhalf;
        i1 = i0 + half - rhalf;
    }
    if (b < num_heads) {
        float* qh = q + ((size_t)row * num_heads + b) * head_dim;
        float x0 = qh[i0], x1 = qh[i1];
        oktin_head_rmsnorm_pair(x0, x1, i0, i1, q_norm_w, rms_eps, s_norm, idx, head_dim);
        qh[i0] = x0 * cs - x1 * sn;
        qh[i1] = x1 * cs + x0 * sn;
        return;
    }
    const int kh = b - num_heads;
    float* kp = k + ((size_t)row * num_kv_heads + kh) * head_dim;
    const float* vp = v + ((size_t)row * num_kv_heads + kh) * head_dim;
    float x0 = kp[i0], x1 = kp[i1];
    oktin_head_rmsnorm_pair(x0, x1, i0, i1, k_norm_w, rms_eps, s_norm, idx, head_dim);
    const float r0 = x0 * cs - x1 * sn, r1 = x1 * cs + x0 * sn;
    kp[i0] = r0; kp[i1] = r1;
    const size_t base = ((size_t)slots[row] * num_kv_heads + kh) * head_dim;
    if (mode == 0) {
        __nv_bfloat16* kc = (__nv_bfloat16*)k_cache;
        __nv_bfloat16* vc = (__nv_bfloat16*)v_cache;
        kc[base + i0] = oktin_f32_to_bf16(r0); kc[base + i1] = oktin_f32_to_bf16(r1);
        vc[base + i0] = oktin_f32_to_bf16(vp[i0]); vc[base + i1] = oktin_f32_to_bf16(vp[i1]);
        return;
    }
    const float v0 = mode == 2 ? vp[idx] : vp[i0];
    const float v1 = mode == 2 ? vp[idx + half] : vp[i1];
    const float km = block_reduce_max_abs_kv(fmaxf(fabsf(r0), fabsf(r1)), s_max_k, idx, half);
    const float vm = block_reduce_max_abs_kv(fmaxf(fabsf(v0), fabsf(v1)), s_max_v, idx, half);
    const float iks = km > 0 ? 127.0f / km : 0.0f;
    const float vmax = mode == 2 ? 7.0f : 127.0f;
    const float ivs = vm > 0 ? vmax / vm : 0.0f;
    int8_t* kc = (int8_t*)k_cache;
    kc[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(r0 * iks)));
    kc[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(r1 * iks)));
    if (mode == 1) {
        int8_t* vc = (int8_t*)v_cache;
        vc[base + i0] = (int8_t)max(-127, min(127, __float2int_rn(v0 * ivs)));
        vc[base + i1] = (int8_t)max(-127, min(127, __float2int_rn(v1 * ivs)));
    } else {
        int a = max(-8, min(7, __float2int_rn(v0 * ivs))) + 8;
        int b4 = max(-8, min(7, __float2int_rn(v1 * ivs))) + 8;
        ((uint8_t*)v_cache)[base / 2 + idx] = (uint8_t)(a | (b4 << 4));
    }
    if (idx == 0) {
        const size_t s = (size_t)slots[row] * num_kv_heads + kh;
        k_scales[s] = km / 127.0f;
        v_scales[s] = vm / vmax;
    }
}

__global__ void kernel_gqa_attention_kv_paged(
    const float* q, const void* k_cache, const void* v_cache,
    const float* k_scales, const float* v_scales, float* out,
    const int* positions, const int* seq_indices, const int* table_offsets,
    const int* pages, int block_size, int rows, int num_heads,
    int num_kv_heads, int head_dim, float scale, int mode
) {
    constexpr int WARPS = 8, ITEMS = 8;
    const int h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    if (row >= rows || h >= num_heads) return;
    const int warp = tid / 32, lane = tid % 32;
    const int kh = h / (num_heads / num_kv_heads);
    const int seq = seq_indices[row];
    const float* qh = q + ((size_t)row * num_heads + h) * head_dim;
    float qr[ITEMS], acc[ITEMS];
    int n = 0;
    for (int d = lane; d < head_dim; d += 32) { qr[n] = __ldg(&qh[d]); acc[n++] = 0.0f; }
    float mx = -1e30f, sum = 0.0f;
    for (int t = warp; t <= positions[row]; t += WARPS) {
        const int slot = pages[table_offsets[seq] + t / block_size] * block_size + t % block_size;
        const size_t base = ((size_t)slot * num_kv_heads + kh) * head_dim;
        const size_t si = (size_t)slot * num_kv_heads + kh;
        const float ks = mode ? __ldg(&k_scales[si]) : 1.0f;
        const float vs = mode ? __ldg(&v_scales[si]) : 1.0f;
        float dot = 0.0f;
        for (int i = 0; i < n; ++i) {
            int d = lane + i * 32;
            float kval = mode ? (float)__ldg(&((const int8_t*)k_cache)[base + d]) * ks
                              : oktin_bf16_to_f32(__ldg(&((const __nv_bfloat16*)k_cache)[base + d]));
            dot = fmaf(qr[i], kval, dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float score = dot * scale;
        const float next = fmaxf(mx, score);
        const float old = sum > 0.0f ? __expf(mx - next) : 0.0f;
        const float cur = __expf(score - next);
        for (int i = 0; i < n; ++i) {
            const int d = lane + i * 32;
            float val;
            if (mode == 0) val = oktin_bf16_to_f32(__ldg(&((const __nv_bfloat16*)v_cache)[base + d]));
            else if (mode == 1) val = (float)__ldg(&((const int8_t*)v_cache)[base + d]) * vs;
            else {
                int packed = __ldg(&((const uint8_t*)v_cache)[base / 2 + d % (head_dim / 2)]);
                val = (float)(((d < head_dim / 2 ? packed : packed >> 4) & 15) - 8) * vs;
            }
            acc[i] = fmaf(cur, val, acc[i] * old);
        }
        sum = fmaf(sum, old, cur); mx = next;
    }
    __shared__ float sm[WARPS], ss[WARPS], sa[WARPS][256];
    if (lane == 0) { sm[warp] = mx; ss[warp] = sum; }
    for (int i = 0; i < n; ++i) sa[warp][lane + i * 32] = acc[i];
    __syncthreads();
    if (tid < head_dim) {
        float all_max = -1e30f, all_sum = 0.0f, all_acc = 0.0f;
        for (int w = 0; w < WARPS; ++w) if (ss[w] > 0.0f) all_max = fmaxf(all_max, sm[w]);
        for (int w = 0; w < WARPS; ++w) if (ss[w] > 0.0f) {
            float alpha = __expf(sm[w] - all_max);
            all_sum += ss[w] * alpha; all_acc += sa[w][tid] * alpha;
        }
        out[((size_t)row * num_heads + h) * head_dim + tid] = all_sum > 0.0f ? all_acc / all_sum : 0.0f;
    }
}

extern "C" int oktin_rope_kv_append_paged(
    float* q, float* k, const float* v, void* kc, void* vc, float* ks, float* vs,
    const float* inv, const int* positions, const int* slots, int rows, int heads,
    int kv_heads, int dim, int rotary_dim, const void* qn, const void* kn, float eps, int mode
) {
    if (rows == 0) return 0;
    if (!q || !k || !v || !kc || !vc || !inv || !positions || !slots || rows < 0 || rows > 65535 ||
        heads <= 0 || kv_heads <= 0 || heads % kv_heads || dim <= 0 || dim > 256 || dim % 2 ||
        mode < 0 || mode > 2 || (mode && (!ks || !vs))) return -1;
    dim3 grid(heads + kv_heads, rows);
    kernel_rope_kv_append_paged<<<grid, dim / 2, 0, decode_stream()>>>(q, k, v, kc, vc, ks, vs,
        inv, positions, slots, rows, heads, kv_heads, dim, rotary_dim,
        (const __nv_bfloat16*)qn, (const __nv_bfloat16*)kn, eps, mode);
    return (int)cudaGetLastError();
}

extern "C" int oktin_gqa_attention_kv_paged(
    const float* q, const void* kc, const void* vc, const float* ks, const float* vs, float* out,
    const int* positions, const int* seqs, const int* offsets, const int* pages, int block_size,
    int rows, int heads, int kv_heads, int dim, float scale, int mode
) {
    if (rows == 0) return 0;
    if (!q || !kc || !vc || !out || !positions || !seqs || !offsets || !pages || block_size <= 0 ||
        rows < 0 || rows > 65535 || heads <= 0 || kv_heads <= 0 || heads % kv_heads ||
        dim <= 0 || dim > 256 || dim % 2 || mode < 0 || mode > 2 || (mode && (!ks || !vs))) return -1;
    dim3 grid(heads, rows);
    kernel_gqa_attention_kv_paged<<<grid, 256, 0, decode_stream()>>>(q, kc, vc, ks, vs, out,
        positions, seqs, offsets, pages, block_size, rows, heads, kv_heads, dim, scale, mode);
    return (int)cudaGetLastError();
}

extern "C" int oktin_cuda_zero_async(void* ptr, size_t bytes, void* stream) {
    return (int)cudaMemsetAsync(ptr, 0, bytes, (cudaStream_t)stream);
}

__global__ void kernel_gather_f32_rows(const float* src, float* dst, const int* rows, int count, int width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)count * width;
    if (i < total) dst[i] = src[(size_t)rows[i / width] * width + i % width];
}
extern "C" int oktin_gather_f32_rows(const float* src, float* dst, const int* rows, int count, int width) {
    if (!src || !dst || !rows || count <= 0 || width <= 0) return -1;
    size_t total = (size_t)count * width;
    if (total > (size_t)INT_MAX) return -1;
    kernel_gather_f32_rows<<<(unsigned)((total + 255) / 256), 256, 0, decode_stream()>>>(src, dst, rows, count, width);
    return (int)cudaGetLastError();
}

#ifdef OKTIN_TRELLIS_MUL1
// PLAN-011: Procedural LUT-free `mul1` trellis GEMV using hardware `__dp4a` (sm_61+).
// Decodes 4 signed int8 weights directly in a 32-bit register via `state * 0x83DCD12Du`
// with zero SRAM/L1 LUT traffic. Accumulates each 256-weight tile into FP32 before moving
// to the next tile to avoid int32 overflow on very large K.
static __device__ __forceinline__ int mul1_dot4_dp4a(uint32_t state, int32_t q_act, int32_t acc) {
    uint32_t w = state * 0x83DCD12Du;
    return oktin_dp4a(static_cast<int32_t>(w), q_act, acc);
}

__global__ void kernel_mul1_gemv_dp4a(
    const uint32_t* __restrict__ states,
    const float* __restrict__ scales,
    const int8_t* __restrict__ q_act,
    float act_scale,
    float* __restrict__ out,
    int out_dim,
    int n_tiles_k,
    int apply_deferred_bias
) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= out_dim) return;
    const int lane = threadIdx.x;
    const int tile_row = row >> 4;
    const int sub_row = row & 15;
    float acc_f32 = 0.0f;

    for (int tk = 0; tk < n_tiles_k; ++tk) {
        const size_t tile_idx = (size_t)tile_row * (size_t)n_tiles_k + (size_t)tk;
        // Each 16x16 tile holds 64 u32 states (16 rows x 4 u32 states/row = 256 int8 weights).
        const uint32_t* row_st = states + tile_idx * 64u + (size_t)sub_row * 4u;
        const int32_t* act_i32 = reinterpret_cast<const int32_t*>(q_act + (size_t)tk * 16u);
        int32_t tile_acc = 0;
        int32_t act_sum = 0;
        if (lane < 4) {
            const int32_t a = act_i32[lane];
            tile_acc = mul1_dot4_dp4a(row_st[lane], a, 0);
            if (apply_deferred_bias) {
                act_sum = (int32_t)(int8_t)(a & 0xFF)
                        + (int32_t)(int8_t)((a >> 8) & 0xFF)
                        + (int32_t)(int8_t)((a >> 16) & 0xFF)
                        + (int32_t)(int8_t)((a >> 24) & 0xFF);
            }
        }
        // Full-warp reduction over the 4 active lanes (lanes 4..31 contribute 0).
        for (int off = 2; off > 0; off >>= 1) {
            tile_acc += __shfl_down_sync(0xFFFFFFFFu, tile_acc, off);
            if (apply_deferred_bias) {
                act_sum += __shfl_down_sync(0xFFFFFFFFu, act_sum, off);
            }
        }
        if (lane == 0) {
            float v = (float)tile_acc;
            if (apply_deferred_bias) {
                v -= 102.0f * (float)act_sum;
            }
            acc_f32 += v * (scales[tile_idx] * (1.0f / 127.0f)) * act_scale;
        }
    }
    if (lane == 0) {
        out[row] = acc_f32;
    }
}

extern "C" int oktin_mul1_gemv_dp4a(
    const uint32_t* states,
    const float* scales,
    const int8_t* q_act,
    float act_scale,
    float* out,
    int out_dim,
    int in_dim,
    int apply_deferred_bias
) {
    if (!states || !scales || !q_act || !out || out_dim <= 0 || in_dim <= 0) return -1;
    if ((out_dim & 15) != 0 || (in_dim & 15) != 0) return -1;
    const int n_tiles_k = in_dim / 16;
    dim3 block(32, 4);
    dim3 grid((out_dim + 3) / 4);
    kernel_mul1_gemv_dp4a<<<grid, block, 0, decode_stream()>>>(
        states, scales, q_act, act_scale, out, out_dim, n_tiles_k, apply_deferred_bias);
    return (int)cudaGetLastError();
}
#endif // OKTIN_TRELLIS_MUL1
