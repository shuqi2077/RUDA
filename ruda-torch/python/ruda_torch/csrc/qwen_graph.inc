using QwenGraphCommand=int (*)(uint32_t,void**,const Descriptor*,size_t,const uint64_t*,size_t,
    const float*,size_t,uint64_t,uint64_t*);
using QwenFlashCommand=int (*)(const Descriptor*,size_t,bool,float);
QwenGraphCommand qwen_graph_native=nullptr;
QwenFlashCommand qwen_flash_native=nullptr;

void qwen_flash(const std::vector<at::Tensor>& tensors,bool causal,double scale) {
  TORCH_CHECK(qwen_flash_native && tensors.size()==4,"Qwen Tensor Core attention unavailable");
  std::vector<Argument> args;args.reserve(4);
  for(const auto& t:tensors){training_tensor(t);args.emplace_back(t);}
  at::assert_no_internal_overlap(tensors[3]);
  for(size_t i=0;i<3;++i)at::assert_no_overlap(tensors[3],tensors[i]);
  std::vector<Descriptor> descriptors;for(const auto& a:args)descriptors.push_back(a.desc);
  check(qwen_flash_native(descriptors.data(),descriptors.size(),causal,float(scale)));
}

class QwenGraphBridge {
  void* plan_=nullptr;
  std::vector<at::Tensor> tensors_;
  std::vector<void*> addresses_;
  c10::DeviceIndex device_index_=0;
  uint64_t stream_=0,kernels_=0;
  std::mutex mutex_;
  void command(uint32_t op,const at::Tensor* input=nullptr,uint64_t length=0) {
    ScopedDeviceIndex device_scope(device_index_);
    uint64_t result=0;
    if(input){Argument arg(*input);check(qwen_graph_native(op,&plan_,&arg.desc,1,nullptr,0,nullptr,0,length,&result));}
    else check(qwen_graph_native(op,&plan_,nullptr,0,nullptr,0,nullptr,0,length,&result));
  }
 public:
  QwenGraphBridge(const std::vector<at::Tensor>& tensors,const std::vector<uint64_t>& dims,
      const std::vector<float>& scalars,uint64_t length):tensors_(tensors) {
    TORCH_CHECK(qwen_graph_native && dims.size()==7 && scalars.size()==2 && tensors.size()==4+9*dims[0],"invalid Qwen graph signature");
    device_index_=resolve_device_index(tensors_[0].device());
    ScopedDeviceIndex device_scope(device_index_);
    stream_=stream_command(0);
    std::vector<Argument> args;args.reserve(tensors.size());
    for(const auto& t:tensors){training_tensor(t);
      TORCH_CHECK(resolve_device_index(t.device())==device_index_,"Qwen graph requires all tensors on the same RUDA device");
      TORCH_CHECK(!t.requires_grad(),"Qwen graph needs detached inference bindings");
      args.emplace_back(t);addresses_.push_back(t.data_ptr());}
    for(size_t i=0;i<tensors.size();++i){
      bool writable=i==3 || (i>=4 && (i-4)%9>=7);
      if(writable){at::assert_no_internal_overlap(tensors[i]);
        for(size_t j=0;j<tensors.size();++j)if(i!=j)at::assert_no_overlap(tensors[i],tensors[j]);}
    }
    std::vector<Descriptor> descriptors;for(const auto& a:args)descriptors.push_back(a.desc);
    check(qwen_graph_native(0,&plan_,descriptors.data(),descriptors.size(),dims.data(),dims.size(),
      scalars.data(),scalars.size(),length,&kernels_));
  }
  ~QwenGraphBridge(){if(plan_){ScopedDeviceIndex device_scope(device_index_);uint64_t ignored=0;if(qwen_graph_native(3,&plan_,nullptr,0,nullptr,0,nullptr,0,0,&ignored))
      std::fprintf(stderr,"RUDA Qwen graph cleanup failed: %s\n",error_native());}}
  void run(const at::Tensor& hidden,uint64_t length,bool eager=false){
    std::lock_guard<std::mutex> guard(mutex_);
    ScopedDeviceIndex device_scope(device_index_);
    TORCH_CHECK(plan_ && stream_command(0)==stream_,"Qwen graph closed or stream changed");
    training_tensor(hidden);
    TORCH_CHECK(resolve_device_index(hidden.device())==device_index_,"Qwen graph hidden state device mismatch");
    for(size_t i=0;i<tensors_.size();++i)TORCH_CHECK(tensors_[i].data_ptr()==addresses_[i],"Qwen graph binding changed");
    for(size_t i=0;i<tensors_.size();++i)if(i==3 || (i>=4 && (i-4)%9>=7))tensors_[i].unsafeGetTensorImpl()->bump_version();
    command(eager?4:1,&hidden,length);
  }
  void close(){std::lock_guard<std::mutex> guard(mutex_);if(plan_)command(3);tensors_.clear();addresses_.clear();}
  void synchronize(){std::lock_guard<std::mutex> guard(mutex_);TORCH_CHECK(plan_,"Qwen graph closed");command(2);}
  uint64_t kernel_count()const{return kernels_;}
};

using DashMoeGraphCommand=int (*)(uint32_t,void**,const Descriptor*,size_t,const uint64_t*,size_t,
    const float*,size_t,const int32_t*,size_t,int32_t*,size_t,uint64_t*);
DashMoeGraphCommand dash_moe_graph_native=nullptr;

class DashMoeGraphBridge {
  void* plan_=nullptr;
  std::vector<at::Tensor> tensors_;
  std::vector<void*> addresses_;
  c10::DeviceIndex device_index_=0;
  uint64_t stream_=0,kernels_=0,batch_=0,num_layers_=0;
  std::mutex mutex_;
 public:
  DashMoeGraphBridge(const std::vector<at::Tensor>& tensors,const std::vector<uint64_t>& int_cfg,
      const std::vector<float>& float_cfg):tensors_(tensors) {
    TORCH_CHECK(dash_moe_graph_native && int_cfg.size()==24 && !tensors.empty(),
                "invalid DASH MoE graph signature");
    batch_=int_cfg[0];
    num_layers_=int_cfg[1];
    device_index_=resolve_device_index(tensors_[0].device());
    ScopedDeviceIndex device_scope(device_index_);
    stream_=stream_command(0);
    std::vector<Argument> args;args.reserve(tensors.size());
    for(const auto& t:tensors){
      training_tensor(t);
      TORCH_CHECK(resolve_device_index(t.device())==device_index_,
                  "DASH MoE graph requires all weight tensors on the same RUDA device");
      TORCH_CHECK(!t.requires_grad(),"DASH MoE graph needs detached inference bindings");
      args.emplace_back(t);
      addresses_.push_back(t.data_ptr());
    }
    std::vector<Descriptor> descriptors;descriptors.reserve(args.size());
    for(const auto& a:args)descriptors.push_back(a.desc);
    check(dash_moe_graph_native(0,&plan_,descriptors.data(),descriptors.size(),
      int_cfg.data(),int_cfg.size(),float_cfg.data(),float_cfg.size(),
      nullptr,0,nullptr,0,&kernels_));
  }
  ~DashMoeGraphBridge(){
    if(plan_){
      ScopedDeviceIndex device_scope(device_index_);
      uint64_t ignored=0;
      if(dash_moe_graph_native(3,&plan_,nullptr,0,nullptr,0,nullptr,0,nullptr,0,nullptr,0,&ignored))
        std::fprintf(stderr,"RUDA DASH MoE graph cleanup failed: %s\n",error_native());
    }
  }
  void load_prefill_slot(uint64_t batch_slot,uint64_t prefill_len,const std::vector<at::Tensor>& cache_tensors){
    std::lock_guard<std::mutex> guard(mutex_);
    ScopedDeviceIndex device_scope(device_index_);
    TORCH_CHECK(plan_ && stream_command(0)==stream_,"DASH MoE graph closed or stream changed");
    TORCH_CHECK(cache_tensors.size()==3*num_layers_,"DASH MoE prefill expects 3*num_layers cache tensors");
    std::vector<Argument> args;args.reserve(cache_tensors.size());
    for(const auto& t:cache_tensors){
      validate(t.device());
      TORCH_CHECK(!t.is_conj() && !t.is_neg() && dtype_code(t.scalar_type())<=2,
                  "DASH MoE prefill cache requires resolved floating RUDA tensors");
      TORCH_CHECK(resolve_device_index(t.device())==device_index_,
                  "DASH MoE prefill cache tensor device mismatch");
      args.emplace_back(t);
    }
    std::vector<Descriptor> descriptors;descriptors.reserve(args.size());
    for(const auto& a:args)descriptors.push_back(a.desc);
    uint64_t u[2]={batch_slot,prefill_len};
    uint64_t ignored=0;
    check(dash_moe_graph_native(1,&plan_,descriptors.data(),descriptors.size(),
      u,2,nullptr,0,nullptr,0,nullptr,0,&ignored));
  }
  std::tuple<std::vector<std::vector<int32_t>>,std::vector<int32_t>,uint64_t> generate(
      const std::vector<uint64_t>& u64_params,const std::vector<int32_t>& i32_inputs){
    std::lock_guard<std::mutex> guard(mutex_);
    ScopedDeviceIndex device_scope(device_index_);
    TORCH_CHECK(plan_ && stream_command(0)==stream_,"DASH MoE graph closed or stream changed");
    TORCH_CHECK(u64_params.size()==10,"DASH MoE generate expects 10 u64 parameters");
    for(size_t i=0;i<tensors_.size();++i)
      TORCH_CHECK(tensors_[i].data_ptr()==addresses_[i],"DASH MoE graph weight binding changed");
    const size_t max_new=std::max<size_t>(1,static_cast<size_t>(u64_params[0]));
    const size_t B=static_cast<size_t>(batch_);
    std::vector<int32_t> out_buf(2*B+B*max_new,0);
    uint64_t replays=0;
    check(dash_moe_graph_native(2,&plan_,nullptr,0,
      u64_params.data(),u64_params.size(),nullptr,0,
      i32_inputs.data(),i32_inputs.size(),out_buf.data(),out_buf.size(),&replays));
    std::vector<std::vector<int32_t>> tokens(B);
    std::vector<int32_t> finishes(B,0);
    size_t cursor=2*B;
    for(size_t b=0;b<B;++b){
      const size_t len_b=static_cast<size_t>(std::max<int32_t>(0,out_buf[b]));
      finishes[b]=out_buf[B+b];
      TORCH_CHECK(cursor+len_b<=out_buf.size(),"DASH MoE output buffer overflow");
      tokens[b].assign(out_buf.begin()+cursor,out_buf.begin()+cursor+len_b);
      cursor+=len_b;
    }
    return {std::move(tokens),std::move(finishes),replays};
  }
  void close(){
    std::lock_guard<std::mutex> guard(mutex_);
    if(plan_){
      ScopedDeviceIndex device_scope(device_index_);
      uint64_t ignored=0;
      check(dash_moe_graph_native(3,&plan_,nullptr,0,nullptr,0,nullptr,0,nullptr,0,nullptr,0,&ignored));
    }
    tensors_.clear();
    addresses_.clear();
  }
  void synchronize(){
    std::lock_guard<std::mutex> guard(mutex_);
    TORCH_CHECK(plan_,"DASH MoE graph closed");
    ScopedDeviceIndex device_scope(device_index_);
    uint64_t ignored=0;
    check(dash_moe_graph_native(4,&plan_,nullptr,0,nullptr,0,nullptr,0,nullptr,0,nullptr,0,&ignored));
  }
  uint64_t kernel_count()const{return kernels_;}
  uint64_t batch_size()const{return batch_;}
};
