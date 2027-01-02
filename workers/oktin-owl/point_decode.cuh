#pragma once
#include "qwen35.cuh"

// Full BF16 vocabulary. Every lane uses the same eight-element packs, two
// FP32 accumulators and shuffle order as Oktin's aligned bf16_gemv_fast.
namespace q35 {
constexpr int vocabulary = 248320, head_blocks = 256;

__global__ void head_winners(const uint4 *__restrict__ weight, const float4 *__restrict__ x,
                             Winner *winners, int rows) {
    constexpr int warps = 8;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    __shared__ float4 input[H/4];
    __shared__ Winner local[warps];
    for (int i=tid; i<H/4; i+=warps*32) input[i]=x[i];
    __syncthreads();
    Winner best = 0;
    for (int r = blockIdx.x * warps + warp; r < rows; r += head_blocks * warps) {
        float even = 0, odd = 0;
#pragma unroll 4
        for (int i=lane; i<H/8; i+=32) {
            uint4 p = weight[r*(H/8)+i];
            float4 a = input[i*2], b = input[i*2+1];
            // Expand BF16 halves by moving the bit pattern into the high half.
            even = fmaf(__uint_as_float(p.x << 16), a.x, even);
            odd  = fmaf(__uint_as_float(p.x & 0xffff0000u), a.y, odd);
            even = fmaf(__uint_as_float(p.y << 16), a.z, even);
            odd  = fmaf(__uint_as_float(p.y & 0xffff0000u), a.w, odd);
            even = fmaf(__uint_as_float(p.z << 16), b.x, even);
            odd  = fmaf(__uint_as_float(p.z & 0xffff0000u), b.y, odd);
            even = fmaf(__uint_as_float(p.w << 16), b.z, even);
            odd  = fmaf(__uint_as_float(p.w & 0xffff0000u), b.w, odd);
        }
        float score = even + odd;
#pragma unroll
        for (int i=16;i;i>>=1) score += __shfl_down_sync(0xffffffff,score,i);
        if (!lane) best = max(best,rank_logit(score,r));
    }
    if (!lane) local[warp] = best;
    __syncthreads();
    if (tid==0) {
        Winner value = 0;
#pragma unroll
        for (int i=0;i<warps;++i) value=max(value,local[i]);
        winners[blockIdx.x]=value;
    }
}

extern "C" int owl35_head(const uint4 *weights, const float4 *input, Winner *work,
                          unsigned *token, cudaStream_t stream) {
    head_winners<<<head_blocks,256,0,stream>>>(weights,input,work,vocabulary);
    best_token<true><<<1,256,0,stream>>>(nullptr,0,work,token);
    return int(cudaGetLastError());
}

// Each launch starts with a validated input token and a budget of at most
// 32 more steps. Only digits and known nonterminal punctuation can continue
// without host validation. A closing delimiter, EOS or unknown piece exits.
struct Output {
    unsigned limit, count, ids[32];
};

#if CUDART_VERSION >= 12040
__global__ void point_step(unsigned *input, const unsigned *token, Span *span,
                           const unsigned char *more, Output *output,
                           cudaGraphConditionalHandle handle) {
    const unsigned id=*token;
    output->ids[output->count++] = id;
    ++span->pos;
    *input = id;
    bool again = id < vocabulary && more[id] && output->count < output->limit;
    cudaGraphSetConditional(handle, unsigned(again));
}
#endif

extern "C" int owl35_loop_supported() {
#if CUDART_VERSION >= 12040
    int version = 0;
    return cudaDriverGetVersion(&version)==cudaSuccess && version>=12040;
#else
    return 0;
#endif
}
extern "C" int owl35_loop_begin(cudaStream_t stream,cudaGraph_t *graph,
                                unsigned long long *handle) {
#if CUDART_VERSION >= 12040
    cudaError_t rc = cudaGraphCreate(graph,0);
    if (rc!=cudaSuccess) return int(rc);
    rc=cudaGraphConditionalHandleCreate(handle,*graph,1,cudaGraphCondAssignDefault);
    if (rc!=cudaSuccess) return int(rc);
    cudaGraphNodeParams node{};
    node.type=cudaGraphNodeTypeConditional;
    node.conditional.handle=*handle;
    node.conditional.type=cudaGraphCondTypeWhile;
    node.conditional.size=1;
    cudaGraphNode_t loop;
#if CUDART_VERSION >= 13000
    rc=cudaGraphAddNode(&loop,*graph,nullptr,nullptr,0,&node);
#else
    rc=cudaGraphAddNode(&loop,*graph,nullptr,0,&node);
#endif
    if (rc!=cudaSuccess) return int(rc);
    return int(cudaStreamBeginCaptureToGraph(stream,node.conditional.phGraph_out[0],
               nullptr,nullptr,0,cudaStreamCaptureModeThreadLocal));
#else
    return int(cudaErrorNotSupported);
#endif
}
extern "C" int owl35_loop_step(cudaStream_t stream, unsigned long long handle,
                               unsigned *input,const unsigned *token,Span *span,
                               const unsigned char *more,Output *output) {
#if CUDART_VERSION >= 12040
    point_step<<<1,1,0,stream>>>(input,token,span,more,output,handle);
    return int(cudaGetLastError());
#else
    return int(cudaErrorNotSupported);
#endif
}
extern "C" int owl35_loop_end(cudaStream_t stream,cudaGraph_t graph,cudaGraphExec_t *exec) {
    // The parent graph owns the conditional body, including on abort.
    cudaGraph_t body=nullptr;
    auto rc=cudaStreamEndCapture(stream,&body);
    if (rc!=cudaSuccess || !exec) return int(rc);
    return int(cudaGraphInstantiate(exec,graph,nullptr,nullptr,0));
}
} // namespace q35
