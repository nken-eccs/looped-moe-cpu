// Q8_0/F32 projection tiles, 16 output rows by up to 8 input vectors.
// Repack immutable weights once without changing the GGUF or its scales.
#include "ggml-cpu-impl.h"
#include <array>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <sys/mman.h>
namespace {
using I=__m512i;
struct alignas(64) Slab {
    I w[8];
    __m512 d;
};
struct Input {
    int v[8];
    int fix;
    float d;
    void set(const float *p){
        auto a=_mm512_loadu_ps(p),b=_mm512_loadu_ps(p+16);
        float m=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a),_mm512_abs_ps(b)));
        d=_cvtsh_ss(_cvtss_sh(m/127.f,0));
        __m512 inv=_mm512_set1_ps(m==0?0:127.f/m);
        auto u=_mm512_cvtps_epi32(_mm512_mul_ps(a,inv)),v1=_mm512_cvtps_epi32(_mm512_mul_ps(b,inv));
        fix=-128*_mm512_reduce_add_epi32(_mm512_add_epi32(u,v1));
        _mm_storeu_si128((__m128i*)v,_mm512_cvtepi32_epi8(u));
        _mm_storeu_si128((__m128i*)(v+4),_mm512_cvtepi32_epi8(v1));
    }
};
struct Mat {const void *data;Slab *buf;size_t bytes;};
struct Dense {
    alignas(64) std::atomic<int> ticket{0};
    alignas(64) Input input[144*128];
    Mat matrices[320]={};
    int count=0;
    Slab *current=nullptr;
    bool fresh=false,enabled=false,head=true,unary=true;
    void clear(){
        for (int i=0;i<count;i++) if(matrices[i].buf)munmap(matrices[i].buf,matrices[i].bytes);
        count=0;
    }
    ~Dense(){clear();}
    void select(const void *addr,int rows,int nb){
        fresh=false;
        for(int i=0;i<count;i++)if(matrices[i].data==addr){current=matrices[i].buf;return;}
        current=nullptr;
        if(count>=320) return;
        auto bytes=sizeof(Slab)*nb*((rows+15)/16);
        auto p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(p==MAP_FAILED) return;
        madvise(p,bytes,MADV_HUGEPAGE);
        current=(Slab*)p;
        matrices[count++]={addr,current,bytes};
        fresh=true;
    }
} dense;

void transpose(const char *w,int stride,Slab *dest,int nb,int first,int last,int rows) {
    auto offset=_mm512_mullo_epi32(_mm512_set1_epi32(stride),_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    auto flip=_mm512_set1_epi8(-128);
    for(int r=first;r<last;r++){
        // The vocabulary has ten rows in its final group. Replicate the
        // last valid row in unused lanes and mask them on writeback.
        if(16*r+16>rows)offset=_mm512_min_epi32(offset,_mm512_set1_epi32((rows-1-16*r)*stride));
        for(int k=0;k<nb;k++){
            const char *p=w+r*16*stride+k*34;
            Slab &s=dest[r*nb+k];
            auto scales=_mm512_i32gather_epi32(offset,p,1);
            s.d=_mm512_cvtph_ps(_mm512_cvtepi32_epi16(scales));
            for(int i=0;i<8;i++)
                s.w[i]=_mm512_xor_si512(flip,_mm512_i32gather_epi32(offset,p+2+i*4,1));
        }
    }
}
template<int N> inline void block(const Slab* __restrict s,const Input* __restrict a,int step,int nb,
                                 float* __restrict out,int stride,__mmask16 valid){
    __m512 sum[N]={};
    for(int k=0;k<nb;k++,a+=step) {
        I tmp[N];
        for(int i=0;i<N;i++)tmp[i]=_mm512_set1_epi32(a[i].fix);
        #pragma GCC unroll 8
        for(int j=0;j<8;j++){
            const I w=s[k].w[j];
            for(int i=0;i<N;i++)tmp[i]=_mm512_dpbusd_epi32(tmp[i],w,_mm512_set1_epi32(a[i].v[j]));
        }
        for(int i=0;i<N;i++){
            __m512 d=_mm512_mul_ps(s[k].d,_mm512_set1_ps(a[i].d));
            sum[i]=_mm512_fmadd_ps(d,_mm512_cvtepi32_ps(tmp[i]),sum[i]);
        }
    }
    for(int i=0;i<N;i++) _mm512_mask_storeu_ps(out+i*stride,valid,sum[i]);
}
} // anonymous
extern "C" void n2_gemm_config(int enabled){
    dense.clear();
    dense.head=!getenv("N2_SKIP_HEAD");
    dense.unary=enabled>0 && !getenv("N2_NO_UNARY");
    dense.enabled=(enabled>0 && !getenv("N2_NO_GEMM"));
}
extern "C" bool n2_gemm(const ggml_compute_params *p,ggml_tensor *dst) {
    const auto w=dst->src[0],x=dst->src[1];
    if(!dense.enabled || w->type!=GGML_TYPE_Q8_0 || x->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
        w->ne[2]!=1||w->ne[3]!=1||x->ne[2]!=1||x->ne[3]!=1||w->nb[0]!=34||x->nb[0]!=4||
        dst->nb[0]!=4||(w->ne[1]>3072&&(!dense.head||w->ne[1]!=200058))||w->ne[0]>4608||x->ne[1]>128||w->ne[0]%32!=0) return false;
    const int nb=w->ne[0]/32, rows=w->ne[1], n=x->ne[1];
    int tid=p->ith,nth=p->nth;
    if(!tid){
        dense.select(w->data,rows,nb);
        dense.ticket.store(nth,std::memory_order_relaxed);
    }
    int nr=(rows+15)/16, first=nr*tid/nth,last=nr*(tid+1)/nth;
    int begin=n*nb*tid/nth,end=n*nb*(tid+1)/nth;
    for(int i=begin;i<end;i++){
        int t=i% n,k=i/n;
        auto src=(const float*)((const char*)x->data+x->nb[1]*t);
        dense.input[i].set(src+32*k);
    }
    ggml_barrier(p->threadpool);
    if(!dense.current) return false;
    // A worker repacks and computes the same row block on first use.
    // Steal only large projections. Small matrices fit in cache already.
    const int tile=(nr>=1024?48:nb>=64 && nr>=64?8:0);
    for(int job=tid;;job=dense.ticket.fetch_add(1,std::memory_order_relaxed)){
      if(tile){
          first=job*tile;
          if(first>=nr)break;
          last=std::min(first+tile,nr);
      }
      if(dense.fresh)transpose((const char*)w->data,w->nb[1],dense.current,nb,first,last,rows);
      for(int r=first;r<last;r++){
        auto s=dense.current+nb*r;
        int stride=dst->nb[1]/sizeof(float);
        auto dest=(float*)dst->data+r*16;
        __mmask16 valid=(1u<<std::min(16,rows-16*r))-1;
        int i=0;
        for(;i+8<=n;i+=8)block<8>(s,dense.input+i,n,nb,dest+i*stride,stride,valid);
        // 3 and 5 columns are common during speculative verification.
        // Process the tail in a single traversal of the weights.
        #define REMAINING(k) case k: block<k>(s,dense.input+i,n,nb,dest+i*stride,stride,valid); break
        switch(n-i){
            REMAINING(1); REMAINING(2); REMAINING(3); REMAINING(4);
            REMAINING(5); REMAINING(6); REMAINING(7);
        }
        #undef REMAINING
      }
      if(!tile)break;
    }
    return true;
}

// glibc's vector math routines preserve the nonlinearities including their
// saturation behavior. Distribute both long logit rows and short FFN rows.
extern "C" __m512 _ZGVeN16v_tanhf(__m512);
extern "C" __m512 _ZGVeN16v_expf(__m512);
extern "C" bool n2_unary(const ggml_compute_params *p,ggml_tensor *dst){
    const auto src=dst->src[0];
    if(!dense.unary || dst->type!=GGML_TYPE_F32 || src->type!=GGML_TYPE_F32 ||
       src->nb[0]!=4 || dst->nb[0]!=4 || !ggml_are_same_shape(src,dst))return false;
    auto op=ggml_get_unary_op(dst);
    if(op!=GGML_UNARY_OP_TANH && op!=GGML_UNARY_OP_SIGMOID)return false;
    const auto off=[](const ggml_tensor *t,int r){
        int i=r%t->ne[1],j=r/t->ne[1]%t->ne[2],k=r/(t->ne[1]*t->ne[2]);
        return (float*)((char*)t->data+i*t->nb[1]+j*t->nb[2]+k*t->nb[3]);
    };
    const int n=dst->ne[0],nr=ggml_nrows(dst),chunks=(n+15)/16;
    const int begin=nr*chunks*p->ith/p->nth,end=nr*chunks*(p->ith+1)/p->nth;
    auto one=_mm512_set1_ps(1);
    for(int idx=begin;idx<end;){
        int r=idx/chunks,first=idx%chunks*16;
        idx=std::min(end,(r+1)*chunks);
        int last=std::min(n,(idx-r*chunks)*16);
        auto x=off(src,r),y=off(dst,r);
        int j=first;
        if(op==GGML_UNARY_OP_TANH){
            for(;j+16<=last;j+=16)_mm512_storeu_ps(y+j,_ZGVeN16v_tanhf(_mm512_loadu_ps(x+j)));
            for(;j<last;j++)y[j]=tanhf(x[j]);
        }else{
            for(;j+16<=last;j+=16){
                auto t=_ZGVeN16v_expf(_mm512_sub_ps(_mm512_setzero_ps(),_mm512_loadu_ps(x+j)));
                _mm512_storeu_ps(y+j,_mm512_div_ps(one,_mm512_add_ps(one,t)));
            }
            for(;j<last;j++)y[j]=1.f/(1.f+expf(-x[j]));
        }
    }
    return true;
}
