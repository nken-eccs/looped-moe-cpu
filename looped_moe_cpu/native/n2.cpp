// Neutrino-2 fast CPU operations. The cache holds only decoded immutable model
// weights, in the same integer representation as the original dot product.
#include "ggml-cpu-impl.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include "packed.hpp"
#include <sys/mman.h>
#include <vector>
#include <utility>
#include <array>
#include <cstdlib>
#include <cstdio>
#include "trellis.hpp"
#if (defined(__APPLE__) && defined(LOOPED_NEON)) || defined(LOOPED_TEST_TEAM)
#define N2_EXPERT_TEAM
#include "expert_team.hpp"
#endif

namespace fast {
#if defined(LOOPED_AVX512)
using I = __m512i;
#else
using I = packed::Bytes;
#endif
constexpr int D = 2304;
constexpr int E = 128;
constexpr int NLAYERS = 24;
constexpr int MAXBATCH = 128;
struct alignas(64) Table {
    int rotated[4096];
    void init(const int8_t *lut){
        for(int j=0;j<1024;j++) for(int a=0;a<4;a++){
            unsigned v=0;
            for (int k=0;k<4;k++) v|=unsigned(128+lut[4*j+((a+k)&3)])<<(k*8);
            std::memcpy(rotated+4*j+a,&v,4);
        }
    }
};
struct Block {
    const n2::Activation *input;
    float *output;
};
struct Work {
    I *stored = nullptr;
    bool fill = false;
    int count = 0;
    Block list[MAXBATCH];
};
struct Level {
    const void *address=nullptr;
    int slot[E]={};
    int allocated=0, capacity=0;
    float score[E]={};
    char *space=nullptr;
};
struct Bank {
    Table lut;
    const void *book=nullptr;
    char *arena=nullptr;
    size_t bytes=0;
    int cap=0;
    int size=0;
    Level lev[NLAYERS*2];
    Work task[E];
    int active[E], nactive=0;
    long hits=0, requests=0, inserts=0;
    bool enabled=false;
    bool trace=false;
    bool direct=false;
    bool compact=false;
#if defined(LOOPED_NEON)
    bool single_all_hits = false;
#endif
    int bonus=0;
    int tile=24;
#ifdef N2_EXPERT_TEAM
    ExpertTeam helpers;
    int bucket=0;
#endif
    alignas(64) std::atomic<int> ticket{0};
    ~Bank() { if(arena) munmap(arena,bytes); }
    void init(int slots){
        if(arena) munmap(arena,bytes);
        arena=nullptr; bytes=0; size=0; next=0; book=nullptr;
        for(auto &l:lev) l=Level{};
        cap=std::clamp(slots,0,E);
#if defined(LOOPED_NEON)
        // The middle twelve banks serve three visits. The benefit of
        // reserving extra slots for them drops as the cache fills up.
        const int extra = cap >= 80 ? 4 : 12;
        bonus=std::min({cap*3/4, E-cap, getenv("N2_LOOP_BONUS") ?
                        std::clamp(atoi(getenv("N2_LOOP_BONUS")),0,18) : extra});
#else
        bonus=std::min({cap/2, E-cap, getenv("N2_LOOP_BONUS") ?
                        std::clamp(atoi(getenv("N2_LOOP_BONUS")),0,18) : 8});
#endif
        int split=getenv("N2_TILE")?atoi(getenv("N2_TILE")):24;
        tile=split>0 && (D/16)%split==0?split:24;
        if(cap>0){
            size_t length=size_t(NLAYERS)*cap*D*(D+D/2);
            void *p=mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
            if (p==MAP_FAILED) cap=0;
            else {
                lanes::hint(p,length);
                arena=(char *)p;
                bytes=length;
            }
        }
#ifdef N2_EXPERT_TEAM
        auto env = std::getenv("N2_HELPERS");
        helpers.reset(slots >= 0 && env ? std::clamp(std::atoi(env), 0, 6) : 0);
#endif
        compact = cap == 0;
        enabled=slots>=0;
        trace=getenv("N2_PROFILE");
#if defined(LOOPED_AVX512)
        direct=getenv("N2_DIRECT");
#else
        direct=true;
#endif
    }
    void plan(const void* addr,int cols,int tokens,const int8_t *raw) {
#if defined(LOOPED_AVX512)
        if (book!=raw) {lut.init(raw);book=raw;}
#else
        (void)raw;
#endif
        if(!cap) return;
        int idx=0;
        while(idx<size && lev[idx].address!=addr) idx++;
        const size_t slot_bytes=size_t(D)*cols;
        if(idx==size){
            if(size>=NLAYERS*2) return;
            size_t offset=next;
            // The two matrices for each physical layer are first used in
            // model order. Layers 6..17 execute three times. Give them more
            // cache space within the same total budget.
            int layer=idx/2;
            int capacity=cap+(layer>=6 && layer<18?bonus:-bonus);
            if(offset+slot_bytes*capacity>bytes)return;
            lev[idx].capacity=capacity;
            lev[idx].address=addr;
            lev[idx].space=arena+offset;
            next+=slot_bytes*capacity;
            ++size;
        }
        Level &l=lev[idx];
#if defined(LOOPED_NEON)
        constexpr float horizon=12.f, keep=.55f, threshold=.76f;
        constexpr int maxCount=4;
#else
        constexpr float horizon=24.f, keep=.65f, threshold=.75f;
        constexpr int maxCount=7;
#endif
        float decay=1.f/(1.f+tokens*(1.f/horizon));
        for(auto &v:l.score)v*=decay;
        for(int i=0;i<nactive;i++) {
            int e=active[i];
            l.score[e]+=std::min(maxCount,task[e].count);
        }
        int order[E];
        std::copy_n(active,nactive,order);
        if(tokens>1) std::sort(order,order+nactive,[&](int a,int b){return l.score[a]>l.score[b];});
        for(int i=0;i<nactive;i++){
            const int e=order[i];
            if(trace)++requests;
            if(l.slot[e]){
                if(trace)++hits;
            }else {
                if(l.allocated<l.capacity) l.slot[e]=++l.allocated;
                else {
                    int victim=-1;
                    float cutoff=(l.score[e]-keep)*threshold;
                    for(int j=0;j<E;j++){
                        if(l.slot[j] && !task[j].count && l.score[j]<cutoff){
                            victim=j;cutoff=l.score[j];
                        }
                    }
                    if(victim<0) continue;
                    l.slot[e]=l.slot[victim];l.slot[victim]=0;
                }
                task[e].fill=true;
                if(trace)++inserts;
            }
            task[e].stored=(I *)(l.space+slot_bytes*(l.slot[e]-1));
        }
#if defined(LOOPED_NEON)
        // Start expensive cache misses first. Only the row work queue is
        // sorted. Outputs still go to the original eight router positions.
        auto cost=[&](int e) {
            const Work &w=task[e];
            return w.count + (w.fill ? 15 : w.stored ? 0 : 10);
        };
        std::sort(active, active+nactive, [&](int a,int b){ return cost(a)>cost(b); });
#endif
        if(trace && idx==47 && cols==D/2){
            fprintf(stderr,"experts hit %ld/%ld new %ld\n",hits,requests,inserts);
            hits=requests=inserts=0;
        }
    }
    size_t next=0;
};
static Bank bank;
static n2::Book oldbook;

#if defined(LOOPED_AVX512)
struct Step { int lo,hi,shift; };
struct Shifts {
    Step byrate[9][144];
    Shifts(){
        for(int r=4;r<=8;r++)for(int j=0;j<144;j++){
            int end=(r&1)*16+(j+1)*r;
            int k=(end-1)/32;
            byrate[r][j]={32*k,32*(k?k-1:(144*r+31)/32-1),32*(k+1)-end};
        }
    }
};
static const Shifts shifts;
static inline void quantize(const float *x,n2::Activation *dst) {
    __m512 a=_mm512_load_ps(x),b=_mm512_load_ps(x+16),c=_mm512_load_ps(x+32),d=_mm512_load_ps(x+48);
    __m512 peak=_mm512_max_ps(_mm512_max_ps(_mm512_abs_ps(a),_mm512_abs_ps(b)),
                               _mm512_max_ps(_mm512_abs_ps(c),_mm512_abs_ps(d)));
    float m=_mm512_reduce_max_ps(peak);
    __m512 inv=_mm512_set1_ps(m==0?0:127.f/m);
    dst->d=m/127.f;
    I q0=_mm512_cvtps_epi32(_mm512_mul_ps(a,inv));
    I q1=_mm512_cvtps_epi32(_mm512_mul_ps(b,inv));
    I q2=_mm512_cvtps_epi32(_mm512_mul_ps(c,inv));
    I q3=_mm512_cvtps_epi32(_mm512_mul_ps(d,inv));
    _mm_storeu_si128((__m128i*)(dst->x+0),_mm512_cvtepi32_epi8(q0));
    _mm_storeu_si128((__m128i*)(dst->x+4),_mm512_cvtepi32_epi8(q1));
    _mm_storeu_si128((__m128i*)(dst->x+8),_mm512_cvtepi32_epi8(q2));
    _mm_storeu_si128((__m128i*)(dst->x+12),_mm512_cvtepi32_epi8(q3));
    dst->bias=-128*_mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(q0,q1),_mm512_add_epi32(q2,q3)));
}
template<int H> static void prepare(const float *x, const float *sign,const float *q,n2::Activation *dst){
    alignas(64) float y[9*H],z[9*H];
    for(int k=0;k<9*H;k+=16)
        _mm512_store_ps(y+k,_mm512_mul_ps(_mm512_loadu_ps(x+k),_mm512_loadu_ps(sign+k)));
    for(int k=0;k<9*H;k+=16){
        __m512 t=_mm512_load_ps(y+k);
        // Each butterfly stores (a+b,a-b) without a reassociation.
        auto f=[](__m512 a,__m512 b,__mmask16 mask){
            return _mm512_mask_sub_ps(_mm512_add_ps(a,b),mask,b,a);
        };
        t=f(t,_mm512_permute_ps(t,0xb1),0xaaaa);
        t=f(t,_mm512_permute_ps(t,0x4e),0xcccc);
        t=f(t,_mm512_shuffle_f32x4(t,t,0xb1),0xf0f0);
        t=f(t,_mm512_shuffle_f32x4(t,t,0x4e),0xff00);
        _mm512_store_ps(y+k,t);
    }
    for(int step=16;step<H;step*=2) for(int j=0;j<9*H;j+=2*step)
        for(int k=j;k<j+step;k+=16){
            auto a=_mm512_load_ps(y+k),b=_mm512_load_ps(y+k+step);
            _mm512_store_ps(y+k,_mm512_add_ps(a,b));
            _mm512_store_ps(y+k+step,_mm512_sub_ps(a,b));
        }
    auto norm=_mm512_set1_ps(1.f/sqrtf((float)H));
    for(int k=0;k<H;k+=16) {
        __m512 a[9];
        for(int i=0;i<9;i++)a[i]=_mm512_mul_ps(_mm512_load_ps(y+i*H+k),norm);
        for(int i=0;i<9;i++){
            auto sum=_mm512_setzero_ps();
            for(int j=0;j<9;j++)sum=_mm512_fmadd_ps(_mm512_set1_ps(q[9*i+j]),a[j],sum);
            _mm512_store_ps(z+i*H+k,sum);
        }
    }
    for(int j=0;j<9*H/64;j++)quantize(z+64*j,dst+j);
}

static inline I state(const uint32_t *src, const Step &s){
    return _mm512_shrdv_epi32(_mm512_loadu_si512(src+s.lo),_mm512_loadu_si512(src+s.hi),_mm512_set1_epi32(s.shift));
}

static inline void paired(I a,I b,I &va,I &vb,const int *lut) {
    // Process two sets of 16 states in one lane-wise hash. A 16 KiB table
    // contains all four rotations. The remaining nibble controls the signs.
    I m=_mm512_mask_mov_epi16(a,0xaaaaaaaa,_mm512_slli_epi32(b,16));
    m=_mm512_mullo_epi16(_mm512_xor_si512(m,_mm512_srli_epi16(m,8)),_mm512_set1_epi16(0x88B5));
    m=_mm512_mullo_epi16(_mm512_xor_si512(m,_mm512_srli_epi16(m,7)),_mm512_set1_epi16(0xDB2D));
    m=_mm512_xor_si512(m,_mm512_srli_epi16(m,9));
    m=_mm512_shldi_epi16(m,m,2);
    auto idx=_mm512_and_si512(m,_mm512_set1_epi32(0x0fff));
    auto idy=_mm512_and_si512(_mm512_srli_epi32(m,16),_mm512_set1_epi32(0x0fff));
    auto u=_mm512_i32gather_epi32(idx,lut,4);
    auto v=_mm512_i32gather_epi32(idy,lut,4);
    auto shuffle=_mm512_broadcast_i32x4(_mm_setr_epi32(0x01010101,0x05050505,0x09090909,0x0d0d0d0d));
    auto neg=_mm512_set1_epi32(0x80402010);
    auto maskA=_mm512_test_epi8_mask(_mm512_shuffle_epi8(m,shuffle),neg);
    auto maskB=_mm512_test_epi8_mask(_mm512_shuffle_epi8(m,_mm512_add_epi8(shuffle,_mm512_set1_epi8(2))),neg);
    va=_mm512_mask_sub_epi8(u,maskA,_mm512_setzero_si512(),u);
    vb=_mm512_mask_sub_epi8(v,maskB,_mm512_setzero_si512(),v);
}
struct Sum { __m512 f; };
static inline __m512 dot(const I *w,const n2::Activation &a,__m512 sum){
    I p=_mm512_set1_epi32(a.bias),q=_mm512_setzero_si512();
    #pragma GCC unroll 8
    for(int k=0;k<16;k+=2){
        p=_mm512_dpbusd_epi32(p,w[k],_mm512_set1_epi32(a.x[k]));
        q=_mm512_dpbusd_epi32(q,w[k+1],_mm512_set1_epi32(a.x[k+1]));
    }
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(p,q)),_mm512_set1_ps(a.d),sum);
}
template<int MODE, bool SINGLE>
static void product(const uint32_t *words,int rate,int nt,const float *scale,int first,int last,const Work &w) {
    const int nw=(144*rate+31)/32, n=SINGLE?1:w.count;
    const Step *steps=shifts.byrate[rate];
    const int *lut=bank.lut.rotated;
    Sum sum[SINGLE?1:MAXBATCH];
    for(int r=first;r<last;r+=16){
        for(int i=0;i<n;i++) sum[i].f=_mm512_setzero_ps();
        for(int j=0;j<nt;++j){
            const uint32_t *tile=words+((r/32)*nt+j)*nw*32+r%32;
            #pragma GCC unroll 1
            for(int b=0;b<9;b++){
                const int g=9*j+b;
                size_t offset=(size_t(r/16)*9*nt+g)*16;
                if constexpr(MODE==0){
                    const I *codes=w.stored+offset;
                    for(int i=0;i<n;i++)sum[i].f=dot(codes,w.list[i].input[g],sum[i].f);
                }else{
                    const Step *s=steps+b*16;
                    I codes[16];
                    if constexpr(MODE==1){
                        // Adjacent 16-bit states overlap. A 32-bit window
                        // ending at state k+1 contains all of state k too.
                        // Keep the high bits until paired() selects the lanes.
                        #pragma GCC unroll 8
                        for(int k=0;k<16;k+=2){
                            I pair=state(tile,s[k+1]);
                            paired(_mm512_srli_epi32(pair,rate),pair,codes[k],codes[k+1],lut);
                        }
                    }else{
                        #pragma GCC unroll 16
                        for(int k=0;k<16;k++){
                            I id=_mm512_and_si512(state(tile,s[k]),_mm512_set1_epi32(65535));
                            codes[k]=_mm512_i32gather_epi32(id,oldbook.entry,4);
                        }
                    }
                    if(w.fill){
                        #pragma GCC unroll 16
                        for(int k=0;k<16;k++)_mm512_stream_si512(w.stored+offset+k,codes[k]);
                    }
                    for(int i=0;i<n;i++)sum[i].f=dot(codes,w.list[i].input[g],sum[i].f);
                }
            }
        }
        auto factor=_mm512_loadu_ps(scale+r);
        for(int i=0;i<n;i++)_mm512_storeu_ps(w.list[i].output+r,_mm512_mul_ps(sum[i].f,factor));
    }
}
#else
#include "slim_experts.hpp"
#endif

// Each work item owns one aligned row range across all tokens routed to
// this expert. A cache fill writes only the same range of its own slot.
struct ExpertRows {
    const int32_t *index;
    const uint32_t *data;
    const float *scale;
    int nt, tile, per, total;

    void drain(int job = -1) const {
        if (job < 0)
            job = bank.ticket.fetch_add(1, std::memory_order_relaxed);
#if defined(LOOPED_AVX512)
        bool streamed = false;
#endif
        for (; job < total; job = bank.ticket.fetch_add(1, std::memory_order_relaxed)) {
            int i = job / per;
            int first = 16 * tile * (job % per), last = first + tile * 16;
            int e = bank.active[i];
            const auto &w = bank.task[e];
            auto idx = index + 2 * e;
            auto words = data + idx[0];
            auto sc = scale + e * D;
            const int mode = w.stored && !w.fill ? 0 : bank.direct ? 2 : 1;

            GGML_ASSERT(idx[1] >= 4 && idx[1] <= 8);
#define CALL(M) (w.count == 1 ? product<M, true> : product<M, false>)(words, idx[1], nt, sc, first, last, w)
            if (mode == 0)
                CALL(0);
#if defined(LOOPED_AVX512)
            else if (mode == 1)
                CALL(1);
#endif
            else
                CALL(2);
#undef CALL
#if defined(LOOPED_AVX512)
            streamed |= w.fill;
#endif
        }
#if defined(LOOPED_AVX512)
        if (streamed)
            _mm_sfence();
#endif
    }
};
} // namespace fast

// Opt-in for the single-context, serialized inference server only.
#ifdef N2_EXPERT_TEAM
extern "C" int n2_team_status() {
    int status = 0;
    for (int i = 0; i < 3; ++i)
        status |= int(fast::bank.helpers.mode[i]) << (2 * i);
    return status;
}
#endif
extern "C" void n2_setup(int slots) { fast::bank.init(slots); }
bool n2_experts(const ggml_compute_params *p,ggml_tensor *dst) {
    using namespace fast;
    if(!bank.enabled)return false;
    auto data=dst->src[0], b=dst->src[1],ids=dst->src[2], index=dst->src[3],scale=dst->src[4];
    const auto *raw=(const int8_t*)dst->src[5]->data;
    const int cols=b->ne[0],nb=b->ne[1], tokens=ids->ne[1],used=ids->ne[0],nt=cols/576;
    if(dst->ne[0]!=D||index->ne[1]!=E||used!=8||tokens>MAXBATCH||(nb!=1&&nb!=8)||(cols!=D&&cols!=D/2))return false;
    const int groups=cols/64;
    auto *inputs=(n2::Activation*)p->wdata;
    if(p->wsize<sizeof(*inputs)*groups*nb*tokens)return false;
    if(p->ith==0) {
        for(int i=0;i<bank.nactive;i++){
            auto &w=bank.task[bank.active[i]];
            w.count=0; w.fill=false; w.stored=nullptr;
        }
        bank.nactive=0;
        for(int t=0;t<tokens;t++) for(int u=0;u<used;u++){
            const int e=*(const int32_t*)((const char*)ids->data+t*ids->nb[1]+u*ids->nb[0]);
            GGML_ASSERT(e>=0&&e<E);
            auto &w=bank.task[e];
            if(w.count==0)bank.active[bank.nactive++]=e;
            GGML_ASSERT(w.count<MAXBATCH);
            w.list[w.count++]={inputs+groups*(t*nb+(nb==1?0:u)),(float*)((char*)dst->data+t*dst->nb[2]+u*dst->nb[1])};
        }
        bank.plan(data->data,cols,tokens,raw);
#if defined(LOOPED_NEON) || defined(N2_EXPERT_TEAM)
        int misses = 0;
        for (int i = 0; i < bank.nactive; ++i) {
            const auto &w = bank.task[bank.active[i]];
            misses += !w.stored || w.fill;
        }
#if defined(LOOPED_NEON)
        bank.single_all_hits = tokens == 1 && !misses;
#endif
#ifdef N2_EXPERT_TEAM
        bank.bucket = tokens > 5 ? 0 : misses * 4 >= bank.nactive ? 1 : 2;
#endif
#endif
        bank.ticket.store(p->nth,std::memory_order_relaxed);
        if(bank.direct)oldbook.prepare(raw);
    }
    for(int i=p->ith;i<nb*tokens;i+=p->nth){
        const float *x=(const float*)((const char*)b->data+(i/nb)*b->nb[2]+(i%nb)*b->nb[1]);
        auto sign=(const float*)dst->src[6]->data,q=(const float*)dst->src[7]->data;
        if(cols==D)prepare<256>(x,sign,q,inputs+i*groups);
        else prepare<128>(x,sign,q,inputs+i*groups);
    }
    ggml_barrier(p->threadpool);
    // Every task owns whole output rows. Neither the order of the
    // accumulations nor the number of active experts is changed.
    int tile=bank.tile;
#if defined(LOOPED_NEON)
    // Subdivide the last expensive expert across the full performance cluster.
    if (tile == 24 && bank.cap && tokens <= 5)
        tile = p->nth <= 6 ? 12 : p->nth <= 12 ? 6 : 4;
#endif
#ifdef N2_EXPERT_TEAM
    auto &team = bank.helpers;
    if (team.enabled()) {
        const int bucket = bank.bucket;
        const auto mode = team.mode[bucket];
        if (mode == ExpertTeam::Shared || (mode == ExpertTeam::Unknown && tokens <= 32)) {
            auto run = [&](bool shared) {
                // Smaller chunks let slower cores leave the queue early.
                const int size = shared ? 6 : tile;
                const int per = (D/16)/size;
                const ExpertRows rows{(const int32_t *)index->data, (const uint32_t *)data->data,
                                      (const float *)scale->data, nt, size, per, bank.nactive*per};
                if (shared && !p->ith)
                    team.publish(rows);
                rows.drain(p->ith);
                if (shared && !p->ith)
                    team.finish();
            };
            if (mode == ExpertTeam::Shared)
                run(true);
            else
                team.calibrate(bucket, p->ith, (float *)dst->data, size_t(tokens)*used*D*sizeof(float), run,
                               [&]{ bank.ticket.store(p->nth, std::memory_order_relaxed); },
                               [&]{ ggml_barrier(p->threadpool); });
            return true;
        }
    }
#endif
    const int per = (D / 16) / tile;
    const ExpertRows rows{(const int32_t *)index->data, (const uint32_t *)data->data,
                          (const float *)scale->data, nt, tile, per, bank.nactive * per};
    rows.drain(p->ith);
    return true;
}
