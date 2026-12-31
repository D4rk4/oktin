#pragma once
#include <cuda_runtime.h>

// Match the image crate's two-pass Catmull-Rom: keep vertical values
// unclamped, normalize at truncated borders, round to RGB8 only at the end.
// Explicit RN operations keep this independent of nvcc --use_fast_math.
namespace owl_resize {
__device__ float cubic(float x) {
    const float t = fabsf(x);
    const float sq = __fmul_rn(t, t), cube = __fmul_rn(sq, t);
    float y = 0.f;
    if (t < 1.f)
        y = __fadd_rn(__fadd_rn(__fmul_rn(9.f, cube), __fmul_rn(-15.f, sq)), 6.f);
    else if (t < 2.f)
        y = __fadd_rn(
            __fadd_rn(__fadd_rn(__fmul_rn(-3.f, cube), __fmul_rn(15.f, sq)), __fmul_rn(-24.f, t)),
            12.f);
    return __fdiv_rn(y, 6.f);
}
template <bool Vertical, typename Src, typename Dst>
__global__ void pass(const Src *src, Dst *dst, int width, int height, int input) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= width * height)
        return;
    const int row = pixel / width, col = pixel % width;
    const int count = Vertical ? height : width;
    const float ratio = __fdiv_rn(float(input), float(count)), s = fmaxf(ratio, 1.f);
    const float center = __fmul_rn(float(Vertical ? row : col) + .5f, ratio);
    int lo = max(0, __float2int_rd(center - 2 * s)),
        hi = min(input, __float2int_ru(center + 2 * s));
    float z = 0.f, v[3] = {};
    for (int i = lo; i < hi; i++)
        z += cubic(__fdiv_rn(i - (center - .5f), s));
    for (int i = lo; i < hi; i++) {
        const float weight = __fdiv_rn(cubic(__fdiv_rn(i - (center - .5f), s)), z);
        const int off = 3 * (Vertical ? (i * width + col) : (row * input + i));
#pragma unroll
        for (int c = 0; c < 3; c++)
            v[c] = __fadd_rn(v[c], __fmul_rn(float(src[off + c]), weight));
    }
#pragma unroll
    for (int c = 0; c < 3; c++) {
        if constexpr (Vertical)
            dst[pixel * 3 + c] = v[c];
        else
            dst[pixel * 3 + c] = static_cast<unsigned char>(roundf(fmaxf(0.f, fminf(v[c], 255.f))));
    }
}
} // namespace owl_resize
inline void resize_rgb(const unsigned char *src, int w, int h, unsigned char *dst, int dw, int dh,
                       float *tmp, cudaStream_t stream) {
    owl_resize::pass<true><<<(w * dh + 255) / 256, 256, 0, stream>>>(src, tmp, w, dh, h);
    owl_resize::pass<false><<<(dw * dh + 255) / 256, 256, 0, stream>>>(tmp, dst, dw, dh, w);
}
