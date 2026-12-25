// Q8_0/F32 projection tiles, one SIMD register of rows by up to 8 inputs.
// Repack immutable weights once without changing the GGUF or its scales.
#include "ggml-cpu-impl.h"
#include <array>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "packed.hpp"
#include <sys/mman.h>
#if defined(LOOPED_SME)
#include "apple_sme.hpp"
#include <chrono>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#endif
namespace {
#if defined(LOOPED_AVX512)
constexpr int Rows=16;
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
#else
#include "slim_gemm.hpp"
#endif
#if defined(LOOPED_SME)
#include "apple_panels.hpp"
ApplePanels panels;
#endif
struct Mat {const void *data;Slab *buf;size_t bytes;};
struct Dense {
    alignas(64) std::atomic<int> ticket{0};
    alignas(64) Input input[144*128];
    Mat matrices[320]={};
    int count=0;
    Slab *current=nullptr;
    bool fresh=false,enabled=false,head=true,compact=false;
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
        auto bytes=sizeof(Slab)*nb*((rows+Rows-1)/Rows);
        auto p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(p==MAP_FAILED) return;
        lanes::hint(p,bytes);
        current=(Slab*)p;
        matrices[count++]={addr,current,bytes};
        fresh=true;
    }
} dense;

#if defined(LOOPED_AVX512)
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
#endif
} // anonymous
extern "C" int n2_sme_status() {
#if defined(LOOPED_SME)
    for (const auto &choice : panels.choices)
        if (choice.use)
            return 2;
    if (panels.supported)
        return 1;
#endif
    return 0;
}
extern "C" void n2_gemm_config(int enabled){
    dense.clear();
    dense.compact=(enabled==2);
#if defined(LOOPED_SME)
    panels.reset(enabled > 0);
#endif
    dense.head=!getenv("N2_SKIP_HEAD");
    dense.enabled=(enabled>0 && !getenv("N2_NO_GEMM"));
}
extern "C" bool n2_gemm(const ggml_compute_params *p,ggml_tensor *dst) {
    const auto w=dst->src[0],x=dst->src[1];
    if(!dense.enabled || w->type!=GGML_TYPE_Q8_0 || x->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
        w->ne[2]!=1||w->ne[3]!=1||x->ne[2]!=1||x->ne[3]!=1||w->nb[0]!=34||x->nb[0]!=4||
        dst->nb[0]!=4||(w->ne[1]>3072&&(!dense.head||w->ne[1]!=200058))||w->ne[0]>4608||x->ne[1]>128||w->ne[0]%32!=0) return false;
    const int nb=w->ne[0]/32, rows=w->ne[1], n=x->ne[1];
    int tid=p->ith,nth=p->nth;
#if defined(LOOPED_NEON)
    const bool stream=dense.compact && rows==200058 && n>=1 && n<=5;
#else
    constexpr bool stream=false;
#endif
    if(!tid){
        if(!stream) dense.select(w->data,rows,nb);
        dense.ticket.store(nth,std::memory_order_relaxed);
    }
    int nr=(rows+Rows-1)/Rows, first=nr*tid/nth,last=nr*(tid+1)/nth;
    int begin=n*nb*tid/nth,end=n*nb*(tid+1)/nth;
    for(int i=begin;i<end;i++){
        int t=i% n,k=i/n;
        auto src=(const float*)((const char*)x->data+x->nb[1]*t);
        dense.input[i].set(src+32*k);
    }
    ggml_barrier(p->threadpool);
#if defined(LOOPED_NEON)
    if (stream) {
        constexpr int chunk = 64;
        for(int job=tid;job*chunk<nr;job=dense.ticket.fetch_add(1,std::memory_order_relaxed)) {
            const int hi=std::min(nr,(job+1)*chunk);
            for(int r=job*chunk;r<hi;r++) {
                auto src=static_cast<const char*>(w->data)+r*Rows*w->nb[1];
                float *out=static_cast<float*>(dst->data)+r*Rows;
                int valid=std::min(Rows,rows-r*Rows);
                int stride=dst->nb[1]/sizeof(float);
                switch(n) {
                case 1: stream_q8<1>(src,w->nb[1],dense.input,nb,out,stride,valid); break;
                case 2: stream_q8<2>(src,w->nb[1],dense.input,nb,out,stride,valid); break;
                case 3: stream_q8<3>(src,w->nb[1],dense.input,nb,out,stride,valid); break;
                case 4: stream_q8<4>(src,w->nb[1],dense.input,nb,out,stride,valid); break;
                case 5: stream_q8<5>(src,w->nb[1],dense.input,nb,out,stride,valid); break;
                }
            }
        }
        return true;
    }
#endif
    if(!dense.current) return false;
#if defined(LOOPED_SME)
    bool wide=panels.prepare(p,dense.current,dense.input,rows,n,nb,dense.fresh);
#endif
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
      int done=0;
      for(int r=first;r<last;r++){
        auto s=dense.current+nb*r;
        int stride=dst->nb[1]/sizeof(float);
        auto dest=(float*)dst->data+r*Rows;
#if defined(LOOPED_AVX512)
        __mmask16 valid=(1u<<std::min(16,rows-16*r))-1;
#else
        int valid=std::min(Rows,rows-Rows*r);
#endif
#if defined(LOOPED_SME)
        if(wide && r%4==0){
            done = (r+4<=last && (r+4)*Rows<=rows && panels.multiply(tid,s,nb,n,dest,stride))
                       ? n/16*16 : 0;
            if(done==n){r+=3;continue;}
        }
#endif
#if defined(LOOPED_NEON)
        // Process two complete groups of rows together on short batches.
        // Never cross a worker boundary or write into a partial last group.
        if (!dense.compact && n >= 1 && n <= 2 && r+1 < last && (r+2)*Rows <= rows) {
            if (n == 1) block_pair<1>(s, dense.input, n, nb, dest, stride);
            else block_pair<2>(s, dense.input, n, nb, dest, stride);
            ++r;
            continue;
        }
#endif
        int i=done;
#if defined(LOOPED_AVX2) && !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
        for(;i+4<=n;i+=4)block<4>(s,dense.input+i,n,nb,dest+i*stride,stride,valid);
#else
        for(;i+8<=n;i+=8)block<8>(s,dense.input+i,n,nb,dest+i*stride,stride,valid);
#endif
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
