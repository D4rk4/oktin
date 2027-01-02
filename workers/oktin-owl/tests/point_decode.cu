// Link the worker's liboktin_kernels.a for the original full BF16 GEMV.
#include "../point_decode.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

using namespace q35;
extern "C" int oktin_bf16_gemv_fast(const void *, const float *, float *, int, int);
static void check(int rc) {
    if (rc) { fprintf(stderr,"CUDA error %d (%s)\n",rc,cudaGetErrorString(cudaError_t(rc))); exit(1); }
}
template<class T> struct Array {
    T *p;
    explicit Array(size_t n) { check(cudaMallocManaged(&p,n*sizeof(T))); }
    Array(const Array&)=delete;
    ~Array() { cudaFree(p); }
    T &operator[](int i){return p[i];}
};

static void head_check(){
    constexpr int n=12289;
    Array<BF> weights(n*H);
    Array<float> x(H), logits(n);
    Array<Winner> work(head_blocks);
    for(int i=0;i<n*H;i++) weights[i]=BF((int((unsigned(i)*2654435761u)>>16)-32768)*1.e-5f);
    for(int i=0;i<H;i++) x[i]=sinf(i*0.0123f);
    for(int trial=0;trial<3;trial++){
        if(trial==1) for(int i=0;i<H;i++) x[i]=0.f;
        if(trial==2) weights[n*H-2]=BF(NAN);
        check(oktin_bf16_gemv_fast(weights.p,x.p,logits.p,n,H));
        head_winners<<<head_blocks,256>>>((uint4*)weights.p,(float4*)x.p,work.p,n);
        check(cudaDeviceSynchronize());
        std::vector<Winner> expected(head_blocks);
        for(int i=0;i<n;i++) {
            float score=logits[i];
            unsigned bits;
            memcpy(&bits,&score,sizeof(bits));
            if(!score)bits=0;
            unsigned key=(bits>>31)? ~bits : bits^0x80000000u;
            Winner value=(bits&0x7fffffffu)>=0x7f800000u ? ~Winner(0) :
                         (Winner(key)<<32)|~unsigned(i);
            unsigned block=(i/8)%head_blocks;
            expected[block]=std::max(expected[block],value);
        }
        for(int i=0;i<head_blocks;i++) if(expected[i]!=work[i]) {
            fprintf(stderr,"head mismatch block=%d trial=%d\n",i,trial);
            exit(2);
        }
    }
    puts("PASS BF16 head winners, exact score bits, ties and invalid logits");
}

__global__ void increment(const unsigned *input,unsigned *token) {
    *token=*input+1;
}

static void loop_check(){
    if(!owl35_loop_supported()){puts("SKIP conditional graph");return;}
    Array<unsigned> input(1),token(1);
    Array<unsigned char> more(64);
    Array<Span> span(1);
    Array<Output> out(1);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    unsigned long long handle=0;
    check(owl35_loop_begin(stream,&graph,&handle));
    increment<<<1,1,0,stream>>>(input.p,token.p);
    check(owl35_loop_step(stream,handle,input.p,token.p,span.p,more.p,out.p));
    check(owl35_loop_end(stream,graph,&exec));
    for(unsigned stop : {6u,1u,40u,32u,3u}){
        for(int i=0;i<64;i++) more[i]=i!=stop;
        span[0]={3999,1,0,0,0};
        input[0]=0;
        out[0]={32,0,{}};
        check(cudaGraphLaunch(exec,nullptr));
        check(cudaDeviceSynchronize());
        unsigned n=std::min(stop,32u);
        if(out[0].count!=n || span[0].pos!=int(3999+n) || input[0]!=n) exit(3);
        for(unsigned i=0;i<n;i++) if(out[0].ids[i]!=i+1)exit(4);
    }
    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
    puts("PASS device loop, EOS boundary, max tokens and graph replay");
}
int main(){head_check();loop_check();}
