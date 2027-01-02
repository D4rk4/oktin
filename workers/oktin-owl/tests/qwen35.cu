// Standalone SM86 checks. No checkpoint required.
#include "../qwen35.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace q35;
static void check(int rc) {
    if (rc) {
        fprintf(stderr, "CUDA error %d\n", rc);
        exit(1);
    }
}
template<class T> struct Array {
    T *p;
    explicit Array(size_t n) { check(cudaMallocManaged(&p, sizeof(T)*n)); }
    Array(const Array &) = delete;
    ~Array() { cudaFree(p); }
    T &operator[](int i) { return p[i]; }
};
static void close_to(float actual, double expected, double tolerance=2e-5) {
    if (!std::isfinite(actual) || fabs(actual-expected)>tolerance) {
        fprintf(stderr,"got %.9g, expected %.9g\n",actual,expected);
        exit(1);
    }
}

static void test_gdn() {
    // One nonzero lane per key and value head lets us compute the recurrence
    // using one scalar per head, independently of the warp implementation.
    constexpr int n=9;
    Array<float> qkv(n*QKV), z(n*H), a(n*Heads), b(n*Heads), history(3*QKV),
        state(H*V), out(n*H), prepared(n*QKV);
    Array<BF> conv_w(QKV*4), log_a(Heads), bias(Heads), gain(V);
    for(int i=0;i<4*QKV;++i) conv_w[i]=BF((i%4+1)*0.25f);
    for(int i=0;i<Heads;++i) log_a[i]=bias[i]=BF(0.f);
    for(int i=0;i<V;++i) gain[i]=BF(0.75f);
    auto input=[](int t,int j) {
        if(t<0 || j%V) return 0.f;
        return (1+(j/V)%7+t)*0.015625f;
    };
    auto prepare=[&] {
        for(int i=0;i<n*QKV;++i) qkv[i]=input(i/QKV,i%QKV);
        for(int i=0;i<n*H;++i) z[i]=0.5f;
        for(int i=0;i<n*Heads;++i) a[i]=b[i]=0.f;
    };
    auto run=[&](int pos,int rows){
        check(owl35_gdn(qkv.p+pos*QKV,z.p+pos*H,a.p+pos*Heads,b.p+pos*Heads,
                        conv_w.p,log_a.p,bias.p,gain.p,history.p,state.p,out.p+pos*H,
                        prepared.p,{pos,rows,0,0,0}));
        check(cudaDeviceSynchronize());
    };
    prepare();
    run(0,n);
    auto filtered=[&](int t,int j){
        double x=0;
        for(int i=0;i<4;++i) x+=input(t-3+i,j)*(i+1)*0.25;
        return x/(1+exp(-x));
    };
    for(int h=0;h<Heads;++h){
        double s=0;
        for(int t=0;t<n;++t){
            auto normalized=[](double x){return x/sqrt(x*x+1e-6);};
            double q=normalized(filtered(t,h/2*V))/sqrt(double(V));
            double k=normalized(filtered(t,K+h/2*V));
            double v=filtered(t,2*K+h*V);
            s*=0.5;
            s+=0.5*(v-s*k)*k;
            double y=s*q;
            double expected=y/sqrt(y*y/V+1e-6)*0.75*0.5/(1+exp(-0.5));
            close_to(out[t*H+h*V],expected);
            close_to(out[t*H+h*V+1],0.);
        }
        close_to(state[h*V*V],s);
    }
    std::vector<float> full(out.p,out.p+n*H);
    prepare();  // A new prompt must ignore all state left by the previous one.
    run(0,2);
    run(2,n-3);
    run(n-1,1);
    for(int i=0;i<n*H;++i) close_to(out[i],full[i],0.);
    puts("PASS GDN recurrence, conv history, reset, split prefill and decode");
}

static void test_attention() {
    // With zero keys the independent causal reference is a prefix mean.
    constexpr int n=8;
    Array<float> q(n*H*2), k(n*KV), v(n*KV), out(n*H);
    Array<BF> qn(D),kn(D),kc(n*KV),vc(n*KV);
    for(int i=0;i<D;++i) {qn[i]=BF(0.25f); kn[i]=BF(0.f);}
    for(int i=0;i<n*2*H;++i) q[i]=i%(2*D)<D ? 1.f : -0.5f;
    for(int i=0;i<n*KV;++i){ k[i]=0; v[i]=float(i/KV+i%KV/D); }
    for(int start : {0,4,7}){
        check(owl35_attention(q.p+2*start*H,k.p+start*KV,v.p+start*KV,qn.p,kn.p,
                               kc.p,vc.p,out.p+start*H,{start,start==0?4:start==4?3:1,1,2,3}));
    }
    check(cudaDeviceSynchronize());
    for(int t=0;t<n;++t) {
        for(int h=0;h<16;++h) {
            for(int d=0;d<D;++d){
                close_to(out[(t*16+h)*D+d],(t*0.5+h/4)/(1+exp(0.5)));
                double value=1.25/sqrt(1.+1e-6);
                if(d<64) {
                    int f=d%32;
                    const int coords[]={1,1+(t-1)/3,1+(t-1)%3};
                    int pos=t==0 ? 0 : t==7 ? 4 : coords[f%3];
                    double angle=pos*pow(1e7,-double(f)/32);
                    value*=cos(angle)+(d<32?-1:1)*sin(angle);
                }
                close_to(q[(t*16+h)*2*D+d],value);
            }
        }
    }
    puts("PASS interleaved partial M-RoPE, GQA, causal cache and output gating");
}

// Capture once and change both the KV write position and the M-RoPE delta.
static void test_graph_positions() {
    constexpr int cap = 4096;
    Array<float> q(2*H), ref(2*H), k(KV), v(KV), out(H), expected(H);
    Array<BF> norms(D), kc(cap*KV), vc(cap*KV), ref_k(cap*KV), ref_v(cap*KV);
    Array<Span> live(1);
    for (int i=0;i<D;++i) norms[i]=BF(0.f);
    for (int i=0;i<KV;++i) { k[i]=(i%7)*0.125f; v[i]=(i%37)*0.0625f; }
    for (int i=0;i<cap*KV;++i) {
        kc[i]=ref_k[i]=BF(0.f);
        vc[i]=ref_v[i]=BF((i/KV)%11*0.25f);
    }
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    check(owl35_attention(q.p,k.p,v.p,norms.p,norms.p,kc.p,vc.p,out.p,
                          {2044,1,4,34,60},live.p,cap,stream));
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    for (auto s : {Span{2044,1,4,34,60},Span{2048,1,4,60,34},
                   Span{2259,1,4,41,55},Span{4095,1,0,0,0}}) {
        for (int i=0;i<2*H;++i) q[i]=ref[i]=float((i+s.pos)%31-15)/16.f;
        live[0]=s;
        check(owl35_attention(ref.p,k.p,v.p,norms.p,norms.p,ref_k.p,ref_v.p,expected.p,s));
        check(cudaGraphLaunch(exec,nullptr));
        check(cudaDeviceSynchronize());
        for (int i=0;i<2*H;++i) close_to(q[i],ref[i],0.);
        for (int i=0;i<H;++i) close_to(out[i],expected[i],0.);
        for (int i=s.pos*KV;i<(s.pos+1)*KV;++i) {
            close_to(float(kc[i]),float(ref_k[i]),0.);
            close_to(float(vc[i]),float(ref_v[i]),0.);
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    puts("PASS graph replay with changing positions, grid and cache length");
}

// Compare all 16 query heads, including the last causal row and distinct
// nonzero keys per KV head. Both paths use the same dot and softmax tree.
static void test_grouped_attention() {
    constexpr int n=33;
    Array<float> q(2*n*H), ref(n*H), out(n*H);
    Array<BF> kc(4096*KV),vc(4096*KV);
    for (int i=0;i<2*n*H;++i) q[i]=float((i*73)%257-128)/98.f;
    for (int i=0;i<4096*KV;++i) {
        kc[i]=BF(float((i*31)%257-128)/112.f);
        vc[i]=BF(float((i*29)%263-131)/173.f);
    }
    for (int limit : {257,2048,2049,4096}) {
        Span s{limit-n,n,0,0,0};
        attend<<<dim3(n,16),256,limit*sizeof(float)>>>(q.p,kc.p,vc.p,ref.p,s,nullptr);
        if (limit<=2048)
            attend_grouped<4><<<dim3(n,4),256,4*limit*sizeof(float)>>>(
                q.p,kc.p,vc.p,out.p,s,nullptr,limit);
        else
            attend_grouped<2><<<dim3(n,8),256,2*limit*sizeof(float)>>>(
                q.p,kc.p,vc.p,out.p,s,nullptr,limit);
        check(cudaDeviceSynchronize());
        for(int i=0;i<n*H;++i) close_to(out[i],ref[i],0.);
    }
    puts("PASS grouped D256 attention exact across both group sizes");
}

static void test_argmax() {
    constexpr int n = 248320;
    Array<float> scores(n);
    Array<unsigned long long> work(256);
    Array<unsigned> token(1);
    auto expect = [&](unsigned expected) {
        check(owl35_argmax(scores.p, n, work.p, token.p));
        check(cudaDeviceSynchronize());
        if (token[0] != expected) {
            fprintf(stderr, "argmax got %u, expected %u\n",token[0],expected);
            exit(1);
        }
    };
    for (int i = 0; i < n; ++i) scores[i] = -3.2e38f;
    expect(0);
    scores[n-1] = -2.7e38f;
    expect(n-1);
    scores[31] = -0.f;
    scores[65536] = 0.f;
    expect(31);
    scores[65536] = scores[759] = scores[100003] = 12.5f;
    expect(759);
    for (float invalid : {NAN, INFINITY, -INFINITY}) {
        scores[n-1] = invalid;
        expect(~0u);
    }
    scores[n-1] = 0.f;
    expect(759);
    puts("PASS checked GPU argmax, ties, extreme values and non-finite logits");
}

int main() {
    test_grouped_attention();
    test_graph_positions();
    test_argmax();
    test_gdn();
    test_attention();
}
