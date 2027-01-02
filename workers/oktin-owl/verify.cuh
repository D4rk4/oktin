#pragma once
#include "point_decode.cuh"

// A speculative row must make exactly the same decision as one decode
// step. The short prefill GEMM multiplies by scale at a different point.
// Keep the 128-bit GEMV packing, lane assignments, inner FMAs and tree.
namespace q35 {
__device__ __forceinline__ float verify_dot(unsigned packed, const float4 *x) {
    float4 a = __ldg(x), b = __ldg(x+1);
    float v = 0.f;
    v = fmaf(float(int( packed        & 15)-8),a.x,v);
    v = fmaf(float(int((packed >>  4) & 15)-8),a.y,v);
    v = fmaf(float(int((packed >>  8) & 15)-8),a.z,v);
    v = fmaf(float(int((packed >> 12) & 15)-8),a.w,v);
    v = fmaf(float(int((packed >> 16) & 15)-8),b.x,v);
    v = fmaf(float(int((packed >> 20) & 15)-8),b.y,v);
    v = fmaf(float(int((packed >> 24) & 15)-8),b.z,v);
    return fmaf(float(int((packed >> 28) & 15)-8),b.w,v);
}

template<int Rows>
__global__ void verify_q4(const uint4 *__restrict__ weight, const BF *__restrict__ scales,
                          const float4 *__restrict__ x, float *__restrict__ out, int n, int k) {
    int col = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (col >= n) return;
    float acc[Rows] = {};
    for (int i=lane; i<k/32; i+=32) {
        uint4 w = __ldg(weight + col*(k/32) + i);
        float scale = float(scales[col*(k/64) + i/2]);
#pragma unroll
        for (int r=0; r<Rows; ++r) {
            const float4 *input=x+r*(k/4)+8*i;
            float dot = verify_dot(w.x,input) + verify_dot(w.y,input+2)
                      + verify_dot(w.z,input+4) + verify_dot(w.w,input+6);
            acc[r] = fmaf(dot,scale,acc[r]);
        }
    }
#pragma unroll
    for (int r=0; r<Rows; ++r) {
        float v=acc[r];
#pragma unroll
        for (int d=16; d; d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
        if (!lane) out[r*n+col]=v;
    }
}

extern "C" int owl35_verify_q4(const uint4 *weights, const BF *scales, const float4 *input,
                              float *out, int m, int n, int k, cudaStream_t stream) {
    if (n <= 0 || k <= 0 || k%256) return int(cudaErrorInvalidValue);
    if (m==3)
        verify_q4<3><<<(n+3)/4,128,0,stream>>>(weights,scales,input,out,n,k);
    else if (m==2)
        verify_q4<2><<<(n+3)/4,128,0,stream>>>(weights,scales,input,out,n,k);
    else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

template<int Rows>
__global__ void verify_winners(const uint4 *__restrict__ weight, const float4 *__restrict__ x,
                             Winner *winners, int rows) {
    constexpr int warps = 8;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // Reuse activation memory for the final reduction. Three verification
    // rows fit in the 48 KiB static shared-memory budget on SM86.
    union Workspace { float4 input[Rows][H/4]; Winner local[Rows][warps]; };
    __shared__ Workspace w;
#pragma unroll
    for (int j=0;j<Rows;++j)
        for (int i=tid; i<H/4; i+=warps*32) w.input[j][i]=x[j*(H/4)+i];
    __syncthreads();
    Winner best[Rows] = {};
    for (int r = blockIdx.x * warps + warp; r < rows; r += head_blocks * warps) {
        float even[Rows]={}, odd[Rows]={};
#pragma unroll 4
        for (int i=lane; i<H/8; i+=32) {
            uint4 p = weight[r*(H/8)+i];
#pragma unroll
            for(int j=0;j<Rows;++j) {
                float4 a = w.input[j][i*2], b = w.input[j][i*2+1];
                even[j] = fmaf(__uint_as_float(p.x << 16), a.x, even[j]);
                odd[j]  = fmaf(__uint_as_float(p.x & 0xffff0000u), a.y, odd[j]);
                even[j] = fmaf(__uint_as_float(p.y << 16), a.z, even[j]);
                odd[j]  = fmaf(__uint_as_float(p.y & 0xffff0000u), a.w, odd[j]);
                even[j] = fmaf(__uint_as_float(p.z << 16), b.x, even[j]);
                odd[j]  = fmaf(__uint_as_float(p.z & 0xffff0000u), b.y, odd[j]);
                even[j] = fmaf(__uint_as_float(p.w << 16), b.z, even[j]);
                odd[j]  = fmaf(__uint_as_float(p.w & 0xffff0000u), b.w, odd[j]);
            }
        }
#pragma unroll
        for(int j=0;j<Rows;++j) {
            float score = even[j]+odd[j];
#pragma unroll
            for (int i=16;i;i>>=1) score += __shfl_down_sync(0xffffffff,score,i);
            if (!lane) best[j] = max(best[j],rank_logit(score,r));
        }
    }
    __syncthreads();
#pragma unroll
    for(int j=0;j<Rows;++j)
        if (!lane) w.local[j][warp] = best[j];
    __syncthreads();
    if (tid<Rows) {
        Winner value = 0;
#pragma unroll
        for (int i=0;i<warps;++i) value=max(value,w.local[tid][i]);
        winners[tid*head_blocks+blockIdx.x]=value;
    }
}

extern "C" int owl35_verify_head(const uint4 *weights, const float4 *input, Winner *work,
                                unsigned *tokens, int m, cudaStream_t stream) {
    if (m==3)
        verify_winners<3><<<head_blocks,256,0,stream>>>(weights,input,work,vocabulary);
    else if (m==2)
        verify_winners<2><<<head_blocks,256,0,stream>>>(weights,input,work,vocabulary);
    else return int(cudaErrorInvalidValue);
    for (int r=0;r<m;++r)
        best_token<true><<<1,256,0,stream>>>(nullptr,0,work+r*head_blocks,tokens+r);
    return int(cudaGetLastError());
}
} // namespace q35
