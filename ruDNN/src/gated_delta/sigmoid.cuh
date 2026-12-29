// Streaming depthwise convolution. History is a three-token ring per layer.
#ifdef RUN_conv
extern "C" __global__ void conv(float *qkv, const float *w, float *history, const int *step) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, pos=step[0];
    float x=qkv[i], y=x*w[i*4+3];
    #pragma unroll
    for(int t=0;t<3;t++) if(pos>=3-t)
        y=fmaf(history[((pos+t)%3)*8192+i],w[4*i+t],y);
    history[(pos%3)*8192+i]=x;
    qkv[i]=y/(1.f+expf(-y));
}
#endif
#ifdef RUN_delta
// A warp owns a column of the 128x128 state; update and read the same
// registers. GGUF permutes repeated V heads into two contiguous sets of 16.
extern "C" __global__ void delta(const float *qkv, const float *ba, const float *a,
                                 const float *dt, float *state, float *y, const int *step) {
    int vi=blockIdx.x*4+threadIdx.x/32, h=vi/128, lane=threadIdx.x&31;
    const float *q=qkv+(h%16)*128, *k=q+2048;
    float alpha=ba[32+h]+dt[h];
    float decay=expf(a[h]*(fmaxf(alpha,0.f)+log1pf(expf(-fabsf(alpha)))));
    float beta=1.f/(1.f+expf(-ba[h]));
    float v[4],pk=0,pq=0,qq=0,kk=0,kq=0;
    #pragma unroll
    for(int b=0;b<4;b++){
        int j=b*32+lane;
        v[b]=step[0]?state[vi*128+j]*decay:0.f;
        pk=fmaf(v[b],k[j],pk); pq=fmaf(v[b],q[j],pq);
        qq=fmaf(q[j],q[j],qq); kk=fmaf(k[j],k[j],kk); kq=fmaf(k[j],q[j],kq);
    }
    #pragma unroll
    for(int s=16;s;s>>=1){
        pk+=__shfl_xor_sync(0xffffffff,pk,s); pq+=__shfl_xor_sync(0xffffffff,pq,s);
        qq+=__shfl_xor_sync(0xffffffff,qq,s); kk+=__shfl_xor_sync(0xffffffff,kk,s);
        kq+=__shfl_xor_sync(0xffffffff,kq,s);
    }
    float invk=rsqrtf(kk+1.e-6f);
    float update=(qkv[4096+vi]-pk*invk)*beta*invk;
    #pragma unroll
    for(int b=0;b<4;b++){
        int j=b*32+lane;
        state[vi*128+j]=fmaf(k[j],update,v[b]);
    }
    if(!lane) y[vi]=fmaf(kq,update,pq)*rsqrtf(128.f*(qq+1.e-6f));
}
#endif
#ifdef RUN_gdn_gate
extern "C" __global__ void gdn_gate(float *v,const float *qkvz,const float *w){
    int i=blockIdx.x*128+threadIdx.x;
    float x=v[i], r=rsqrtf(block_sum(x*x)/128.f+1.e-6f);
    v[i]=x*r*w[threadIdx.x]*sigmoid(qkvz[8192+i]);
}
#endif
