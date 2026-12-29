// Single token QSA. Text M-RoPE positions coincide on the three axes.
// Q/G interleaved per head; K and V follow all 16 pairs.
#ifdef RUN_rope_kv
extern "C" __global__ void rope_kv(float *qkv,const float *qw,const float *kw,
                                   float *cache,const int *step) {
    int h=blockIdx.x,i=threadIdx.x,p=step[0];
    float *x=qkv+((h<16)?h*512:8192+(h-16)*256);
    float a=x[i], r=rsqrtf(block_sum(a*a)/256.f+1.e-6f);
    float z=a*r*(h<16?qw[i]:kw[i]);
    float out=rotary(z,i,p);
    if(h<16) x[i]=out;
    else {
        int j=i+(h-16)*256;
        cache[p*1024+j]=out;
        cache[p*1024+512+j]=qkv[8704+j];
    }
}
#endif
#ifdef RUN_pool
extern "C" __global__ void pool(const float *k,const float *w,float *tail,float *keys,const int *step){
    int i=threadIdx.x,p=step[0];
    if(p%4!=3){ tail[(p%4)*128+i]=k[i]; return; }
    float z=.25f*(tail[i]+tail[128+i]+tail[256+i]+k[i]);
    z*=rsqrtf(block_sum(z*z)/128.f+1.e-6f)*w[i];
    keys[(p/4)*128+i]=rotary(z,i,p-3);
}
#endif
#ifdef RUN_qsa_score
extern "C" __global__ void qsa_score(const float *q,const float *w,const float *keys,
                                     float *scores,const int *step){
    int i=threadIdx.x; float k=keys[blockIdx.x*128+i], score=0;
    for(int h=0;h<4;h++){
        float z=q[h*128+i];
        z*=rsqrtf(block_sum(z*z)/128.f+1.e-6f)*w[i];
        z=rotary(z,i,step[0]);
        score+=fmaxf(0.f,block_sum(z*k));
    }
    if(!i) scores[blockIdx.x]=score;
}
#endif
#ifdef RUN_select_groups
// Select the 512 largest nonnegative scores by radix threshold. Emit ties
// in cache order and append the incomplete group separately in attention.
extern "C" __global__ void select_groups(const float *scores,int *groups,const int *step){
    int i=threadIdx.x, n=(step[0]+1)/4;
    unsigned lo=0; int rank=512;
    for(int b=30;b>=0;b--){
        unsigned split=lo|(1u<<b); int c=0;
        for(int j=i;j<n;j+=256) c+=(__float_as_uint(scores[j])>=split);
        if(block_sum(float(c))>=rank) lo=split;
    }
    if(i==0){
        int used=0;
        for(int j=0;j<n;j++) if(__float_as_uint(scores[j])>lo) groups[used++]=j;
        for(int j=0;j<n&&used<512;j++) if(__float_as_uint(scores[j])==lo) groups[used++]=j;
    }
}
#endif
#ifdef RUN_attend
extern "C" __global__ void attend(const float *qkv,const float *cache,const int *groups,
                                 float *y,const int *step){
    __shared__ float s[2052];
    __shared__ int sg[512];
    int h=blockIdx.x,i=threadIdx.x,n=step[0]+1,full=n/4;
    int ng=min(512,full);
    int keep=ng*4, count=keep+n%4;
    if(full>512){
        for(int g=i;g<ng;g+=256) sg[g]=groups[g];
    }
    __syncthreads();
    const float *q=qkv+h*512;
    cache+=(h/8)*256;
    // One warp per score; the last partial group never competes for budget.
    for(int t=i/32;t<count;t+=8){
        int p=full<=512?t:(t<keep?4*sg[t/4]+t%4:4*full+t-keep);
        float dot=0;
        for(int j=i%32;j<256;j+=32) dot=fmaf(q[j],cache[p*1024+j],dot);
        for(int d=16;d;d/=2) dot+=__shfl_down_sync(0xffffffff,dot,d);
        if(!(i%32)) s[t]=dot*.0625f;
    }
    __syncthreads();
    float m=-1.e38f;
    for(int t=i;t<count;t+=256) m=fmaxf(s[t],m);
    m=block_max(m);
    float z=0;
    for(int t=i;t<count;t+=256) z+=(s[t]=expf(s[t]-m));
    z=block_sum(z);
    float acc=0;
    for(int t=0;t<count;t++){
        int p=full<=512?t:(t<keep?4*sg[t/4]+t%4:4*full+t-keep);
        acc=fmaf(s[t],cache[p*1024+512+i],acc);
    }
    y[h*256+i]=(acc/z)*sigmoid(q[i+256]);
}
#endif
