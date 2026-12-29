// GGML block layouts / IQ4 codebook: see THIRD_PARTY_NOTICES.md.
// Decode directly into registers, one warp per output row; never expand the expert bank.
typedef unsigned char byte_t;
__device__ __forceinline__ float fp16(const byte_t *p) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(*(const unsigned short *)p));
    return f;
}
__device__ __constant__ signed char iq4[16] = {
    -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113
};
__device__ __forceinline__ float unpack(const byte_t *p, int i, int t) {
    int j=i&255, g=j/32, lane=i&31;
    if(t==0) return ((const float*)p)[i];
    if(t==30) return __uint_as_float((unsigned)((const unsigned short*)p)[i]<<16);
    if(t==1) return fp16(p+2*i);
    if(t==8) {
        p+=34*(i/32);
        return fp16(p)*(float)(signed char)p[2+lane];
    }
    if(t==2 || t==3 || t==6 || t==7) {
        int high=t>=6, affine=t&1, h=2+2*affine;
        p+=(h+16+4*high)*(i/32);
        int q=(p[h+4*high+(lane&15)]>>(4*(lane/16)))&15;
        if(high) q|=((p[h+lane/8]>>(lane&7))&1)<<4;
        return fp16(p)*(q-(affine?0:(8<<high)))+(affine?fp16(p+2):0.f);
    }
    if(t==12 || t==13) {
        int hi=t==13;
        p+=(i/256)*(144+32*hi);
        const byte_t *s=p+4;
        int d=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int m=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        int q=(p[16+32*hi+32*(g/2)+lane]>>(4*(g&1)))&15;
        if(hi) q|=((p[16+lane]>>g)&1)<<4;
        return fp16(p)*d*q-fp16(p+2)*m;
    }
    if(t==14) {
        p+=210*(i/256);
        int lo=(p[j/128*64+(j&63)]>>(4*((j/64)&1)))&15;
        int hi=(p[128+j/128*32+lane]>>(2*(g&3)))&3;
        return fp16(p+208)*(float)(signed char)p[192+j/16]*((lo|(hi<<4))-32);
    }
    if(t==11) {
        p+=110*(i/256);
        int b=j/16;
        int scale=((p[96+(b&7)]>>(4*(b/8)))&15)|(((p[104+(b&3)]>>(2*(b/4)))&3)<<4);
        int q=(p[32+j/128*32+lane]>>(2*(g&3)))&3;
        return fp16(p+108)*(scale-32)*(q-((p[lane]>>g&1)?0:4));
    }
    if(t==20 || t==23) {
        p+=t==20?18*(i/32):136*(i/256);
        float d=fp16(p);
        if(t==23) {
            int s=((p[4+g/2]>>(4*(g&1)))&15)|(((p[2+g/4]>>(2*(g&3)))&3)<<4);
            d*=s-32;
        }
        int code=(p[(t==20?2:8+16*g)+(lane&15)]>>(4*(lane/16)))&15;
        return d*iq4[code];
    }
    return __int_as_float(0x7fc00000); // unreachable: host validates all dtypes
}
#if defined(RUN_embed)
extern "C" __global__ void embed(const byte_t *w, const int *step, float *x, const int *desc) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=unpack(w+(unsigned long long)step[1]*desc[2],i,desc[0]);
    for(int h=0;h<4;h++) x[h*2048+i]=v;
}
#endif
#if defined(RUN_mv)
extern "C" __global__ void mv(const byte_t *w, const float *x, float *y,
                              const int *routing, const int *desc) {
    __shared__ float sx[8192];
    const int lane=threadIdx.x&31;
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int slot=blockIdx.y;
    const int t=desc[0], k=desc[1], row_bytes=desc[2], n=desc[3], mode=desc[4], off=desc[5];
    if(mode==2) x+=slot*k;
    const float *xp=x;
    if(k<=8192) {
        for(int i=threadIdx.x;i<k;i+=blockDim.x) sx[i]=x[i];
        __syncthreads();
        xp=sx;
    }
    if(row>=n) return;
    int wr=mode?n*routing[slot]+row:row;
    w+=(unsigned long long)wr*row_bytes;
    float sum=0.f;
#ifndef RUDA_GENERIC_GEMV
    if(t==12 || t==13) {
        float hi_sum=0.f;
        int hi=t==13;
        for(int i=0;i<k;i+=256,w+=144+32*hi) {
            float d=fp16(w), m=fp16(w+2);
            const byte_t *s=w+4;
            int extra=hi?w[16+lane]:0;
            #pragma unroll
            for(int g=0;g<8;g+=2){
                int a=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                int b=g<4?s[g+1]&63:(s[g+5]&15)|((s[g-3]>>6)<<4);
                int c=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                int e=g<4?s[g+5]&63:(s[g+5]>>4)|((s[g+1]>>6)<<4);
                int u=w[16+hi*32+g*16+lane];
                int lo=(u&15)|(((extra>>g)&1)<<4);
                int up=(u>>4)|(((extra>>(g+1))&1)<<4);
                sum=fmaf(d*a*lo-m*c,xp[i+32*g+lane],sum);
                hi_sum=fmaf(d*b*up-m*e,xp[i+32*g+32+lane],hi_sum);
            }
        }
        sum+=hi_sum;
    } else if(t==14) {
        float hi_sum=0.f;
        const int sub=lane>>4;
        for(int i=0;i<k;i+=256,w+=210) {
            float d=fp16(w+208);
            #pragma unroll
            for(int h=0;h<2;h++) {
                const byte_t *ql=w+h*64;
                int qh=w[128+h*32+lane];
                const signed char *sc=(const signed char *)(w+192+h*8);
                const float *xh=xp+i+h*128+lane;
                int ql0=ql[lane];
                int ql1=ql[32+lane];
                int q0=((ql0&15)|((qh&3)<<4))-32;
                int q1=((ql1&15)|(((qh>>2)&3)<<4))-32;
                int q2=((ql0>>4)|(((qh>>4)&3)<<4))-32;
                int q3=((ql1>>4)|(((qh>>6)&3)<<4))-32;
                sum=fmaf(d*(float)sc[0+sub]*(float)q0,xh[0],sum);
                hi_sum=fmaf(d*(float)sc[2+sub]*(float)q1,xh[32],hi_sum);
                sum=fmaf(d*(float)sc[4+sub]*(float)q2,xh[64],sum);
                hi_sum=fmaf(d*(float)sc[6+sub]*(float)q3,xh[96],hi_sum);
            }
        }
        sum+=hi_sum;
    } else if(t==23) {
        float hi_sum=0.f;
        const int nib_shift=4*(lane>>4);
        const int byte_off=lane&15;
        for(int i=0;i<k;i+=256,w+=136) {
            float d=fp16(w);
            unsigned sh=(unsigned)w[2]|((unsigned)w[3]<<8);
            #pragma unroll
            for(int g=0;g<8;g+=2) {
                int sl0=(w[4+g/2])&15;
                int sl1=(w[4+g/2]>>4)&15;
                float dg0=d*(float)((sl0|(((sh>>(2*g))&3)<<4))-32);
                float dg1=d*(float)((sl1|(((sh>>(2*(g+1)))&3)<<4))-32);
                int c0=(w[8+16*g+byte_off]>>nib_shift)&15;
                int c1=(w[8+16*(g+1)+byte_off]>>nib_shift)&15;
                sum=fmaf(dg0*(float)iq4[c0],xp[i+32*g+lane],sum);
                hi_sum=fmaf(dg1*(float)iq4[c1],xp[i+32*(g+1)+lane],hi_sum);
            }
        }
        sum+=hi_sum;
    } else if(t==20) {
        const int nib_shift=4*(lane>>4);
        const int byte_off=2+(lane&15);
        for(int i=lane;i<k;i+=32,w+=18) {
            int code=(w[byte_off]>>nib_shift)&15;
            sum=fmaf(fp16(w)*(float)iq4[code],xp[i],sum);
        }
    } else if(t==11) {
        const int b_hi=lane>>4;
        for(int i=0;i<k;i+=256,w+=110) {
            float d=fp16(w+108);
            int hm=w[lane];
            #pragma unroll
            for(int h=0;h<2;h++) {
                int qs=w[32+h*32+lane];
                #pragma unroll
                for(int sub=0;sub<4;sub++) {
                    int g=h*4+sub;
                    int b=2*g+b_hi;
                    int sc=((w[96+(b&7)]>>(4*(b>>3)))&15)|(((w[104+(b&3)]>>(2*(b>>2)))&3)<<4);
                    int q=((qs>>(2*sub))&3)-(((hm>>g)&1)?0:4);
                    sum=fmaf(d*(float)(sc-32)*(float)q,xp[i+32*g+lane],sum);
                }
            }
        }
    } else if(t==8) {
        for(int i=lane;i<k;i+=32,w+=34)
            sum=fmaf(fp16(w)*(float)(signed char)w[2+lane],xp[i],sum);
    } else if(t==0) {
        const float *wf=(const float *)w;
        for(int i=lane;i<k;i+=32) sum=fmaf(wf[i],xp[i],sum);
    } else if(t==1) {
        for(int i=lane;i<k;i+=32) sum=fmaf(fp16(w+2*i),xp[i],sum);
    } else if(t==30) {
        const unsigned short *wb=(const unsigned short *)w;
        for(int i=lane;i<k;i+=32) sum=fmaf(__uint_as_float((unsigned)wb[i]<<16),xp[i],sum);
    } else
#endif
    {
        for(int i=lane;i<k;i+=32) sum=fmaf(unpack(w,i,t),xp[i],sum);
    }
    for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane) y[off+slot*n+row]=sum;
}
#endif
