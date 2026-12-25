// AVX2 and NEON. Adjacent codes overlap in the bitstream. Extract both
// from a single window and reuse decoded rows across every routed token.
template<int H> static void prepare(const float *x,const float *sign,const float *q,n2::Activation *dst){
    alignas(64) float y[9*H],z[9*H];
    for(int k=0;k<9*H;k++) y[k]=x[k]*sign[k];
    for(int step=1;step<H;step*=2) {
        for(int j=0;j<9*H;j+=2*step) {
            for(int k=j;k<j+step;k++){
                const float a=y[k],b=y[k+step];
                y[k]=a+b;
                y[k+step]=a-b;
            }
        }
    }
    const auto norm=lanes::broadcast(1.f/sqrtf(float(H)));
    for(int k=0;k<H;k+=lanes::width){
        lanes::Vec a[9];
        for(int j=0;j<9;j++) a[j]=lanes::read(y+j*H+k)*norm;
        for(int i=0;i<9;i++){
            auto sum=lanes::broadcast(0.f);
            for(int j=0;j<9;j++)
                sum=lanes::multiply_add(lanes::broadcast(q[i*9+j]),a[j],sum);
            lanes::write(z+i*H+k,sum);
        }
    }
    for(int j=0;j<9*H/64;j++){
        auto &a=dst[j];
        a.d=packed::pack<64>(z+64*j,a.x,a.bias);
    }
}

inline void decode_pair(const uint32_t *src, const Step &s,int rate, I *w) {
    const int *lookup=oldbook.entry;
#if defined(LOOPED_AVX2)
    auto lo=_mm256_loadu_si256(reinterpret_cast<const I*>(src+s.lo));
    auto hi=_mm256_loadu_si256(reinterpret_cast<const I*>(src+s.hi));
    auto bits=_mm256_or_si256(_mm256_srl_epi32(lo,_mm_cvtsi32_si128(s.shift)),
                              _mm256_sll_epi32(hi,_mm_cvtsi32_si128(32-s.shift)));
    const auto mask=_mm256_set1_epi32(65535);
    auto first=_mm256_srl_epi32(bits,_mm_cvtsi32_si128(rate));
    w[0]=_mm256_i32gather_epi32(lookup,_mm256_and_si256(first,mask),4);
    w[1]=_mm256_i32gather_epi32(lookup,_mm256_and_si256(bits,mask),4);
#else
    // NEON has no gather. Independent scalar loads let the core overlap
    // codebook access. Each group packs four output rows for one SDOT.
    int pairs[2][4];
    for(int i=0;i<4;i++) {
        uint64_t window=(uint64_t(src[s.hi+i])<<32)|src[s.lo+i];
        auto bits=uint32_t(window>>s.shift);
        pairs[0][i]=lookup[(bits>>rate)&65535];
        pairs[1][i]=lookup[bits&65535];
    }
    std::memcpy(w,pairs,sizeof(pairs));
#endif
}

template<int MODE,bool SINGLE>
static void product(const uint32_t *words,int rate,int nt,const float *scale,int first,int last,const Work &w){
    constexpr int Width=lanes::width;
    const int nw=(144*rate+31)/32,n=SINGLE?1:w.count;
    const Step *steps=shifts.byrate[rate];
    lanes::Vec sum[SINGLE?1:MAXBATCH];
    for(int r=first;r<last;r+=Width){
        for(int i=0;i<n;i++) sum[i]=lanes::broadcast(0.f);
        for(int j=0;j<nt;++j){
            const uint32_t *tile=words+((r/32)*nt+j)*nw*32+r%32;
            for(int b=0;b<9;b++){
                const int g=9*j+b;
                const size_t offset=(size_t(r/Width)*9*nt+g)*16;
                I decoded[16];
                const I *codes;
                if constexpr(MODE==0) {
                    codes=w.stored+offset;
                } else {
                    const Step *s=steps+b*16;
                    #pragma GCC unroll 8
                    for(int k=0;k<16;k+=2) decode_pair(tile,s[k+1],rate,decoded+k);
                    if(w.fill) std::memcpy(w.stored+offset,decoded,sizeof(decoded));
                    codes=decoded;
                }
                for(int i=0;i<n;i++){
                    const auto &a=w.list[i].input[g];
                    auto v=packed::dot<16>(codes,a.x,a.bias);
                    sum[i]=lanes::multiply_add(v,lanes::broadcast(a.d),sum[i]);
                }
            }
        }
        auto factor=lanes::read(scale+r);
        for(int i=0;i<n;i++) lanes::write(w.list[i].output+r,sum[i]*factor);
    }
}
