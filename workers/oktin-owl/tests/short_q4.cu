// Link the same liboktin_kernels.a as the worker for direct FP32 comparisons.
#include "../short_q4.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

extern "C" int oktin_q4_gemm_prefill(const unsigned char *, const void *, const float *,
                                      float *, int, int, int);
static void check(int rc) {
    if (rc) { fprintf(stderr,"CUDA error %d\n",rc); exit(1); }
}
template<class T> struct Buffer {
    T *p;
    explicit Buffer(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(p); }
};

static void compare(int m, int n, int k, int runs) {
    Buffer<unsigned> w(n*k/8);
    Buffer<__nv_bfloat16> scales(n*k/64);
    Buffer<float> x(m*k), ref(m*n), out(m*n);
    std::vector<unsigned> packed(n*k/8);
    std::vector<__nv_bfloat16> gain(n*k/64);
    std::vector<float> input(m*k), a(m*n), b(m*n);
    for (unsigned i=0;i<packed.size();++i) packed[i]=(i*2654435761u) ^ (i*9719u+153);
    for (unsigned i=0;i<gain.size();++i) gain[i]=__nv_bfloat16((1+i%19)*0.0007f);
    for (unsigned i=0;i<input.size();++i) input[i]=sinf(i*0.017f);
    check(cudaMemcpy(w.p,packed.data(),packed.size()*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(scales.p,gain.data(),gain.size()*2,cudaMemcpyHostToDevice));
    check(cudaMemcpy(x.p,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    auto baseline=[&]{check(oktin_q4_gemm_prefill((unsigned char*)w.p,scales.p,x.p,ref.p,m,n,k));};
    auto optimized=[&]{check(owl_short::owl35_short_q4(w.p,scales.p,(float4*)x.p,out.p,m,n,k,0));};
    baseline(); optimized();
    check(cudaMemcpy(a.data(),ref.p,a.size()*4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(),out.p,b.size()*4,cudaMemcpyDeviceToHost));
    for (size_t i=0;i<a.size();++i) {
        if (!std::isfinite(b[i]) || a[i]!=b[i]) {
            fprintf(stderr,"m=%d n=%d k=%d index %zu got %g expected %g\n",m,n,k,i,b[i],a[i]);
            exit(2);
        }
    }
    auto time=[&](auto launch){
        cudaEvent_t start,stop;
        check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
        check(cudaEventRecord(start));
        for(int i=0;i<runs;++i) launch();
        check(cudaEventRecord(stop)); check(cudaEventSynchronize(stop));
        float ms; check(cudaEventElapsedTime(&ms,start,stop));
        check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
        return ms/runs;
    };
    float old_ms=time(baseline), new_ms=time(optimized);
    printf("m=%d n=%d k=%d exact, %.3f -> %.3f ms (%.2fx)\n",m,n,k,old_ms,new_ms,old_ms/new_ms);
}

int main(int argc, char **) {
    for(int m : {2,3,4,5,8,9,15,16,31,32,55,63}) compare(m,36,320,1);
    if(argc==1) {
        for(int m : {4,24,48,59,63}) compare(m,4096,4096,12);
        compare(56,4096,12288,8);
        compare(56,12288,4096,8);
    }
}
