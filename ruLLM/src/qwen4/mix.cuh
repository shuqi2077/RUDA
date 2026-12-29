// Each CTA normalizes exactly one stream. The converter has folded (1+gamma).
#ifdef RUN_hc_norm
extern "C" __global__ void hc_norm(const float *x,const float *w,float *out){
    int base=2048*blockIdx.x;
    float sum=0;
    for(int i=threadIdx.x;i<2048;i+=256) sum=fmaf(x[base+i],x[base+i],sum);
    float s=rsqrtf(block_sum(sum)/2048.f+1.e-6f);
    for(int i=threadIdx.x;i<2048;i+=256) out[base+i]=x[base+i]*s*w[base+i];
}
#endif
#ifdef RUN_hc_low
extern "C" __global__ void hc_low(float *x){
    int i=threadIdx.x;
    float u=x[i]*.25f;
    x[i]=u*sigmoid(u);
}
#endif
#ifdef RUN_mix
extern "C" __global__ void mix(const float *normal,const float *gate,float *y){
    int i=blockIdx.x*256+threadIdx.x;
    float s=0;
    for(int b=0;b<4;b++,i+=2048) s=fmaf(normal[i],sigmoid(gate[i]),s);
    y[i-8192]=.25f*s;
}
#endif
#ifdef RUN_inject
extern "C" __global__ void inject(float *streams,const float *v,const float *down){
    int i=blockIdx.x*256+threadIdx.x;
    streams[i]+=2.f*sigmoid(.25f*down[256+i/2048])*v[i%2048];
}
#endif
#ifdef RUN_ple
extern "C" __global__ void ple(float *streams, const float *key, const float *query,
                               const float *v, const float *gamma, const float *conv,
                               float *hist, const int *step){
    int base=blockIdx.x*2048, pos=step[0];
    float dot=0, vv=0;
    for(int j=threadIdx.x;j<2048;j+=256){
        dot=fmaf(query[base+j],key[base+j],dot);
        vv=fmaf(v[j],v[j],vv);
    }
    dot=block_sum(dot)*rsqrtf(2048.f);
    float gate=sigmoid(dot==0?0:copysignf(sqrtf(fmaxf(fabsf(dot),1.e-6f)),dot));
    float inv=rsqrtf(block_sum(vv)*gate*gate/2048.f+1.e-6f);
    for(int j=threadIdx.x;j<2048;j+=256){
        int i=base+j;
        float val=gate*v[j], z=val*inv*gamma[i], y=z*conv[i*4+3];
        for(int b=0;b<3;b++) if(pos>=9-3*b)
            y=fmaf(hist[((pos+3*b)%9)*8192+i],conv[i*4+b],y);
        hist[(pos%9)*8192+i]=z;
        streams[i]+=val+y*sigmoid(y);
    }
}
#endif
#ifdef RUN_route
// Exact stable top-8, softmax renormalized over selected experts.
extern "C" __global__ void route(const float *logits, int *selected, float *probs){
    __shared__ float scores[256];
    __shared__ int id[256];
    int i=threadIdx.x; float x=logits[i];
    for(int r=0;r<8;r++){
        scores[i]=x; id[i]=i;
        __syncthreads();
        for(int d=128;d;d/=2){
            if(i<d && (scores[i]<scores[i+d] || (scores[i]==scores[i+d] && id[i]>id[i+d]))){
                scores[i]=scores[i+d]; id[i]=id[i+d];
            }
            __syncthreads();
        }
        int pick=id[0];
        if(i==0) selected[r]=pick;
        if(i==pick) x=-1.e38f;
        __syncthreads();
    }
    if(!i){
        float total=0;
        for(int r=0;r<8;r++) total+=(probs[r]=expf(logits[selected[r]]-logits[selected[0]]));
        for(int r=0;r<8;r++) probs[r]/=total;
    }
}
#endif
#ifdef RUN_swiglu
extern "C" __global__ void swiglu(const float *gate,const float *up,float *out){
    int i=blockIdx.x*256+threadIdx.x;
    // Fused weights store [gate;up] separately within each expert.
    int j=gate==up?(i/512)*1024+i%512:i;
    float g=gate[j];
    out[i]=g*sigmoid(g)*up[j+(gate==up?512:0)];
}
#endif
#ifdef RUN_reduce_experts
extern "C" __global__ void reduce_experts(const float *expv, const float *probs,
                       const float *sh_gate,float *output){
    int i=blockIdx.x*256+threadIdx.x;
    float s=output[i]*sigmoid(sh_gate[0]);
    for(int r=0;r<8;r++) s=fmaf(probs[r],expv[2048*r+i],s);
    output[i]=s;
}
#endif
