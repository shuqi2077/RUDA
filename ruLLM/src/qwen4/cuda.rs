//! Source tasks use the same ComputeClient, device queue, allocator, and
//! NVRTC cache as generated Ruda kernels. No separate CUDA context or FFI.
use ruda::runtime::{
    client::ComputeClient,
    compiler::{CompilationError, Compiler, RudaTask},
    id::KernelId, kernel::{CompiledKernel, KernelMetadata},
    server::{ExecutionMode, KernelArguments, RudaCount, RudaDim},
};
use ruda_core::{bytes::Bytes, ir::{ElemType, StorageType, UIntKind},kernel::BufferIOAttr};
use ruda_driver_cuda::{CudaCompiler, CudaDevice, CudaRuntime};
use ruda_kernel::dsl::Runtime;
use std::hash::{DefaultHasher, Hash, Hasher};

pub(super) use ruda::runtime::server::Handle;
type Client = ComputeClient<CudaRuntime>;

const HELPERS: &str = r#"
__device__ __forceinline__ float sigmoid(float x){return 1.f/(1.f+expf(-x));}
template<bool MAX>
__device__ __forceinline__ float reduce_cta(float x){
    __shared__ float buf[32];
    int lane=threadIdx.x&31, w=threadIdx.x/32;
    for(int d=16;d;d/=2){
        float a=__shfl_down_sync(0xffffffff,x,d);
        x=MAX?fmaxf(x,a):x+a;
    }
    if(!lane) buf[w]=x;
    __syncthreads();
    if(w==0){
        x=lane<blockDim.x/32?buf[lane]:(MAX?-1.e38f:0.f);
        for(int d=16;d;d/=2){
            float a=__shfl_down_sync(0xffffffff,x,d);
            x=MAX?fmaxf(x,a):x+a;
        }
        if(!lane) buf[0]=x;
    }
    __syncthreads();
    float r=buf[0];
    __syncthreads();
    return r;
}
__device__ float block_sum(float x){return reduce_cta<false>(x);}
__device__ float block_max(float x){return reduce_cta<true>(x);}
__device__ float rotary(float z,int i,int pos){
    __shared__ float rot[64];
    if(i<64) rot[i]=z;
    __syncthreads();
    if(i<64){
        float a=pos*powf(1.e7f,-(i%32)/32.f);
        z=z*cosf(a)+(i<32?-1.f:1.f)*rot[i^32]*sinf(a);
    }
    __syncthreads();
    return z;
}
"#;

struct Op {
    name: &'static str,
    threads: u32,
    source_hash: u64,
    generic: bool,
}

impl KernelMetadata for Op {
    fn name(&self) -> &'static str { self.name }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().ruda_dim(RudaDim::new_1d(self.threads))
            .info((self.name,self.source_hash,self.generic))
    }
    fn address_type(&self) -> StorageType { ElemType::UInt(UIntKind::U32).into() }
}
const MIX: &str = include_str!("mix.cuh");
const QSA: &str = include_str!("qsa.cuh");
const GDN: &str = rudnn::gated_delta::CUDA_GDN_SIGMOID;
const GEMV: &str = rublas::tensor_ggml::CUDA_DECODE;

impl RudaTask<CudaCompiler> for Op {
    fn compile(&self, _: &mut CudaCompiler, _: &<CudaCompiler as Compiler>::CompilationOptions,
               _: ExecutionMode, _: StorageType) -> Result<CompiledKernel<CudaCompiler>,CompilationError> {
        let body = match self.name {
            "embed" | "mv" => GEMV,
            "conv" | "delta" | "gdn_gate" => GDN,
            "rope_kv" | "pool" | "qsa_score" | "select_groups" | "attend" => QSA,
            _ => MIX,
        };
        let flags=if self.generic {"#define RUDA_GENERIC_GEMV"}else{""};
        Ok(CompiledKernel {
            io: None, debug_info: None, repr: None, debug_name: Some(self.name),
            ruda_dim: RudaDim::new_1d(self.threads), entrypoint_name: self.name.to_owned(),
            source: format!("#define RUN_{}\n{flags}\n{HELPERS}\n{body}\n", self.name),
        })
    }
}

pub(super) struct Gpu { client: Client, hash: u64, generic: bool }
impl Gpu {
    pub fn new(device: &CudaDevice) -> Self {
        let mut h=DefaultHasher::new();
        (HELPERS,MIX,QSA,GDN,GEMV).hash(&mut h);
        let generic=std::env::var("RUDA_Q4_GENERIC_GEMV").as_deref()==Ok("1");
        Self { client: CudaRuntime::client(device), hash:h.finish(), generic }
    }
    pub fn run(&self, name:&'static str, blocks:usize, groups:usize, threads:u32, args:&[&Handle]) {
        let op=Op {name,threads,source_hash:self.hash,generic:self.generic && name=="mv"};
        // Do not mark multi-hundred-MB read-only weights as producers.
        // A split projection writes part of its output, so retain the earlier rows.
        use BufferIOAttr::{ReadOnly as R,ReadWrite as RW,WriteOnly as W};
        let io:&[_]=match name {
            "mv"=>&[R,R,RW,R,R],
            "embed"=>&[R,R,W,R],
            "hc_norm"|"mix"|"swiglu"=>&[R,R,W],
            "hc_low"=>&[RW],
            "inject"|"gdn_gate"=>&[RW,R,R],
            "route"=>&[R,W,W],
            "reduce_experts"=>&[R,R,R,RW],
            "ple"=>&[RW,R,R,R,R,R,RW,R],
            "conv"=>&[RW,R,RW,R],
            "delta"=>&[R,R,R,R,RW,W,R],
            "rope_kv"=>&[RW,R,R,RW,R],
            "pool"=>&[R,R,RW,RW,R],
            "qsa_score"|"attend"=>&[R,R,R,W,R],
            "select_groups"=>&[R,W,R],
            _=>unreachable!(),
        };
        assert_eq!(io.len(),args.len());
        let mut bindings=KernelArguments::new();
        bindings.buffers=args.iter().map(|&h| h.clone().binding()).collect();
        bindings.declared_io.buffers=io.to_vec();
        self.client.launch(Box::new(op),RudaCount::Static(blocks as u32,groups as u32,1),
                           bindings);
    }
    pub fn alloc(&self, count:usize) -> Handle { self.client.empty(count*4) }
    pub fn upload(&self, bytes:Vec<u8>) -> Handle { self.client.create(Bytes::from_bytes_vec(bytes)) }
    pub fn ints(&self, data:&[usize]) -> Handle {
        self.upload(data.iter().flat_map(|&x|(x as u32).to_le_bytes()).collect())
    }
    pub fn sync(&self) -> Result<(),String> {
        ruda_core::future::block_on(self.client.sync()).map_err(|e|format!("{e:?}"))
    }
    pub fn logits(&self, handle:&Handle) -> Result<Vec<f32>,String> {
        let bytes=self.client.read_one(handle.clone()).map_err(|e|format!("{e:?}"))?;
        let values:Vec<_>=bytes.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
        if values.iter().any(|v| !v.is_finite()) { return Err("non-finite output logits".into()); }
        Ok(values)
    }
}
