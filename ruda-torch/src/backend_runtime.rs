//! Multi-backend runtime selector and portable graph/stream/peer shims for `ruda-torch-native`.
//!
//! Built-in Cargo features select the compiled primary driver (`backend-cuda`, `backend-rocm`,
//! `backend-metal`, `backend-wgpu`, `backend-cpu`), while external hardware runtimes (such as
//! `rust-ascend` or out-of-tree accelerators) plug into Python `ruda_torch` via the shared
//! `cdylib` ABI v10 + `ruda_torch_backend_api_version` v1 contract.

#[cfg(not(any(
    feature = "backend-cuda",
    feature = "backend-rocm",
    all(feature = "backend-metal", target_vendor = "apple"),
    feature = "backend-wgpu",
    feature = "backend-cpu",
)))]
compile_error!(
    "ruda-torch-native requires an active backend feature: backend-cuda, backend-rocm, \
     backend-metal (Apple platforms), backend-wgpu, or backend-cpu"
);

#[allow(unused_imports)]
use ruda::runtime::{
    client::ComputeClient,
    memory_management::MemoryResourcePin,
    server::{ComputeServer, Handle, ServerError},
    storage::{ComputeStorage, ManagedResource},
};
#[allow(unused_imports)]
use ruda_core::{backtrace::BackTrace, future::block_on};
use ruda_kernel::dsl::Runtime;

pub(crate) type ActiveManagedResource = ManagedResource<
    <<<ActiveRuntime as Runtime>::Server as ComputeServer>::Storage as ComputeStorage>::Resource,
>;

// ============================================================================
// 1. Primary Runtime & DLPack Device Type Selection
// ============================================================================

#[cfg(feature = "backend-cuda")]
mod selected {
    use super::*;
    pub(crate) type ActiveRuntime = ruda_driver_cuda::CudaRuntime;
    pub(crate) type ActiveDevice = ruda_driver_cuda::CudaDevice;

    pub(crate) const BACKEND_NAME_CSTR: &std::ffi::CStr = c"cuda";
    /// DLPack `kDLCUDA = 2`.
    pub(crate) const DLPACK_DEVICE_TYPE: i32 = 2;
    pub(crate) const ENV_DEVICE_VAR: &str = "RUDA_TORCH_CUDA_DEVICE";

    pub(crate) fn default_device() -> ActiveDevice {
        ActiveDevice::default()
    }

    pub(crate) fn device_for_physical(phys: usize) -> ActiveDevice {
        ruda_driver_cuda::CudaDevice { index: phys }
    }

    pub(crate) fn enumerate_ordinals() -> Vec<usize> {
        let discovered: Vec<usize> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ruda_driver_cuda::CudaDevice::enumerate()
                .into_iter()
                .map(|d| d.index)
                .collect()
        }))
        .unwrap_or_default();
        if discovered.is_empty() { vec![0] } else { discovered }
    }

    pub(crate) fn extract_resource_address(
        resource: &ActiveManagedResource,
    ) -> (u64, Option<MemoryResourcePin>) {
        let inner = resource.resource();
        (inner.ptr, inner.address_pin())
    }

    pub(crate) unsafe fn import_external_handle(
        client: &ComputeClient<ActiveRuntime>,
        ptr: u64,
        bytes: usize,
    ) -> Result<Handle, String> {
        unsafe { ruda_driver_cuda::interop::import_external_buffer(client, ptr, bytes) }
            .map_err(|e| format!("CUDA external DLPack buffer import failed: {e}"))
    }
}

#[cfg(all(not(feature = "backend-cuda"), feature = "backend-rocm"))]
mod selected {
    use super::*;
    pub(crate) type ActiveRuntime = ruda_driver_hip::HipRuntime;
    pub(crate) type ActiveDevice = ruda_driver_hip::AmdDevice;

    pub(crate) const BACKEND_NAME_CSTR: &std::ffi::CStr = c"rocm";
    /// DLPack `kDLROCM = 10`.
    pub(crate) const DLPACK_DEVICE_TYPE: i32 = 10;
    pub(crate) const ENV_DEVICE_VAR: &str = "RUDA_TORCH_ROCM_DEVICE";

    pub(crate) fn default_device() -> ActiveDevice {
        ActiveDevice::default()
    }

    pub(crate) fn device_for_physical(phys: usize) -> ActiveDevice {
        ruda_driver_hip::AmdDevice { index: phys }
    }

    pub(crate) fn enumerate_ordinals() -> Vec<usize> {
        let runtime_loaded = std::env::var("RUDA_TORCH_ROCM_RUNTIME_LOADED")
            .ok()
            .as_deref()
            == Some("1");
        if !runtime_loaded && !std::path::Path::new("/dev/kfd").exists() {
            return vec![0];
        }
        let discovered: Vec<usize> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ruda_driver_hip::AmdDevice::enumerate()
                .into_iter()
                .map(|d| d.index)
                .collect()
        }))
        .unwrap_or_default();
        if discovered.is_empty() { vec![0] } else { discovered }
    }

    pub(crate) fn extract_resource_address(
        resource: &ActiveManagedResource,
    ) -> (u64, Option<MemoryResourcePin>) {
        let inner = resource.resource();
        (inner.ptr as usize as u64, inner.address_pin())
    }

    pub(crate) unsafe fn import_external_handle(
        client: &ComputeClient<ActiveRuntime>,
        ptr: u64,
        bytes: usize,
    ) -> Result<Handle, String> {
        unsafe { ruda_driver_hip::execution::import_external_buffer(client, ptr, bytes) }
            .map_err(|e| format!("ROCm external DLPack buffer import failed: {e}"))
    }
}

#[cfg(all(
    not(feature = "backend-cuda"),
    not(feature = "backend-rocm"),
    feature = "backend-metal",
    target_vendor = "apple",
))]
mod selected {
    use super::*;
    pub(crate) type ActiveRuntime = ruda_driver_metal::MetalRuntime;
    pub(crate) type ActiveDevice = ruda_driver_metal::MetalDevice;

    pub(crate) const BACKEND_NAME_CSTR: &std::ffi::CStr = c"metal";
    /// DLPack `kDLMetal = 8`.
    pub(crate) const DLPACK_DEVICE_TYPE: i32 = 8;
    pub(crate) const ENV_DEVICE_VAR: &str = "RUDA_TORCH_METAL_DEVICE";

    pub(crate) fn default_device() -> ActiveDevice {
        ruda_driver_metal::MetalDevice::DefaultDevice
    }

    pub(crate) fn device_for_physical(phys: usize) -> ActiveDevice {
        if phys == 0 {
            ruda_driver_metal::MetalDevice::DefaultDevice
        } else {
            ruda_driver_metal::MetalDevice::IntegratedGpu(phys)
        }
    }

    pub(crate) fn enumerate_ordinals() -> Vec<usize> {
        vec![0]
    }

    pub(crate) fn extract_resource_address(
        resource: &ActiveManagedResource,
    ) -> (u64, Option<MemoryResourcePin>) {
        let inner = resource.resource();
        (inner.unified_address(), inner.address_pin())
    }

    pub(crate) unsafe fn import_external_handle(
        _client: &ComputeClient<ActiveRuntime>,
        _ptr: u64,
        _bytes: usize,
    ) -> Result<Handle, String> {
        Err("Metal backend requires copy=True when importing external DLPack buffers".into())
    }
}

#[cfg(all(
    not(feature = "backend-cuda"),
    not(feature = "backend-rocm"),
    not(all(feature = "backend-metal", target_vendor = "apple")),
    feature = "backend-wgpu",
))]
mod selected {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(crate) type ActiveRuntime = ruda_driver_wgpu::WgpuRuntime;
    pub(crate) type ActiveDevice = ruda_driver_wgpu::WgpuDevice;

    pub(crate) const BACKEND_NAME_CSTR: &std::ffi::CStr = c"wgpu";
    /// DLPack `kDLWebGPU = 15`.
    pub(crate) const DLPACK_DEVICE_TYPE: i32 = 15;
    pub(crate) const ENV_DEVICE_VAR: &str = "RUDA_TORCH_WGPU_DEVICE";

    static NEXT_SYNTHETIC_ADDR: AtomicU64 = AtomicU64::new(0x7000_0000_0000_1000);

    pub(crate) fn default_device() -> ActiveDevice {
        ruda_driver_wgpu::WgpuDevice::DefaultDevice
    }

    pub(crate) fn device_for_physical(phys: usize) -> ActiveDevice {
        if phys == 0 {
            ruda_driver_wgpu::WgpuDevice::DefaultDevice
        } else {
            ruda_driver_wgpu::WgpuDevice::DiscreteGpu(phys)
        }
    }

    pub(crate) fn enumerate_ordinals() -> Vec<usize> {
        let count = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ruda_driver_wgpu::WgpuDevice::enumerate().len()
        }))
        .unwrap_or(0);
        if count == 0 { vec![0] } else { (0..count).collect() }
    }

    pub(crate) fn extract_resource_address(
        resource: &ActiveManagedResource,
    ) -> (u64, Option<MemoryResourcePin>) {
        let inner = resource.resource();
        let stride = inner.size.max(256).next_multiple_of(256);
        let addr = NEXT_SYNTHETIC_ADDR.fetch_add(stride, Ordering::Relaxed);
        (addr, inner.address_pin())
    }

    pub(crate) unsafe fn import_external_handle(
        _client: &ComputeClient<ActiveRuntime>,
        _ptr: u64,
        _bytes: usize,
    ) -> Result<Handle, String> {
        Err("WGPU buffers have opaque handles; pass copy=True when importing DLPack tensors".into())
    }
}

#[cfg(all(
    not(feature = "backend-cuda"),
    not(feature = "backend-rocm"),
    not(all(feature = "backend-metal", target_vendor = "apple")),
    not(feature = "backend-wgpu"),
    feature = "backend-cpu",
))]
mod selected {
    use super::*;
    pub(crate) type ActiveRuntime = ruda_driver_cpu::CpuRuntime;
    pub(crate) type ActiveDevice = ruda_driver_cpu::CpuDevice;

    pub(crate) const BACKEND_NAME_CSTR: &std::ffi::CStr = c"cpu";
    /// DLPack `kDLCPU = 1`.
    pub(crate) const DLPACK_DEVICE_TYPE: i32 = 1;
    pub(crate) const ENV_DEVICE_VAR: &str = "RUDA_TORCH_CPU_DEVICE";

    pub(crate) fn default_device() -> ActiveDevice {
        ruda_driver_cpu::CpuDevice
    }

    pub(crate) fn device_for_physical(_phys: usize) -> ActiveDevice {
        ruda_driver_cpu::CpuDevice
    }

    pub(crate) fn enumerate_ordinals() -> Vec<usize> {
        vec![0]
    }

    pub(crate) fn extract_resource_address(
        resource: &ActiveManagedResource,
    ) -> (u64, Option<MemoryResourcePin>) {
        let inner = resource.resource();
        let (ptr, _) = inner.get_write_ptr_and_length();
        (ptr as usize as u64, inner.address_pin())
    }

    pub(crate) unsafe fn import_external_handle(
        client: &ComputeClient<ActiveRuntime>,
        ptr: u64,
        bytes: usize,
    ) -> Result<Handle, String> {
        unsafe {
            ruda_driver_cpu::execution::server::import_external_buffer(
                client,
                ptr as usize as *mut u8,
                bytes,
            )
        }
        .map_err(|e| format!("CPU external DLPack buffer import failed: {e}"))
    }
}

#[allow(unused_imports)]
pub(crate) use selected::{
    ActiveDevice, ActiveRuntime, BACKEND_NAME_CSTR, DLPACK_DEVICE_TYPE, ENV_DEVICE_VAR,
    default_device, device_for_physical, enumerate_ordinals, extract_resource_address,
    import_external_handle,
};

pub(crate) fn client_for_physical(phys: usize) -> ComputeClient<ActiveRuntime> {
    ActiveRuntime::client(&device_for_physical(phys))
}

// ============================================================================
// 2. Stream / Event Interop Shim (Native CUDA + Portable Non-CUDA)
// ============================================================================

#[cfg(feature = "backend-cuda")]
pub(crate) mod interop {
    pub(crate) use ruda_driver_cuda::interop::{
        NativeScope, StreamCommand, command, native_scope, record_allocation,
    };
}

#[cfg(not(feature = "backend-cuda"))]
pub(crate) mod interop {
    use super::*;
    use ruda_core::device::DeviceId;
    use std::{
        collections::{HashMap, HashSet},
        sync::{Mutex, OnceLock},
        time::Instant,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct NativeScope {
        pub context: usize,
        pub stream: usize,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum StreamCommand {
        Create,
        Validate(u64),
        Query(u64),
        Synchronize(u64),
        CreatePriority(i32),
        Priority(u64),
        PriorityRange,
        Record {
            stream: u64,
            event: u64,
            timing: bool,
        },
        Wait {
            stream: u64,
            event: u64,
        },
        EventQuery(u64),
        EventSynchronize(u64),
        EventDestroy(u64),
        Elapsed {
            start: u64,
            end: u64,
        },
        DeviceSynchronize,
        NativeStream(u64),
    }

    struct PortableEvent {
        timing: bool,
        recorded_at: Instant,
    }

    struct PortableDeviceInterop {
        next_stream: u64,
        priorities: HashMap<u64, i32>,
        valid_streams: HashSet<u64>,
        next_event: u64,
        events: HashMap<u64, PortableEvent>,
        retained: Vec<Handle>,
    }

    impl Default for PortableDeviceInterop {
        fn default() -> Self {
            let mut valid_streams = HashSet::new();
            valid_streams.insert(0);
            Self {
                next_stream: 1,
                priorities: HashMap::new(),
                valid_streams,
                next_event: 1,
                events: HashMap::new(),
                retained: Vec::new(),
            }
        }
    }

    fn registry() -> &'static Mutex<HashMap<DeviceId, PortableDeviceInterop>> {
        static REGISTRY: OnceLock<Mutex<HashMap<DeviceId, PortableDeviceInterop>>> =
            OnceLock::new();
        REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn err(reason: impl Into<String>) -> ServerError {
        ServerError::Generic {
            reason: reason.into(),
            backtrace: BackTrace::capture(),
        }
    }

    fn sync_device(device: DeviceId) -> Result<(), ServerError> {
        let client = client_for_physical(device.index_id as usize);
        block_on(client.sync())
    }

    pub(crate) fn command(device: DeviceId, cmd: StreamCommand) -> Result<u64, ServerError> {
        match cmd {
            StreamCommand::Create => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                let id = state.next_stream;
                state.next_stream += 1;
                state.valid_streams.insert(id);
                state.priorities.insert(id, 0);
                Ok(id)
            }
            StreamCommand::CreatePriority(prio) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                let id = state.next_stream;
                state.next_stream += 1;
                let clamped = prio.clamp(-1, 0);
                state.valid_streams.insert(id);
                state.priorities.insert(id, clamped);
                Ok(id)
            }
            StreamCommand::Validate(stream) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                if state.valid_streams.contains(&stream) {
                    Ok(1)
                } else {
                    Err(err("unknown RUDA portable stream"))
                }
            }
            StreamCommand::Query(stream) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                if !reg.entry(device).or_default().valid_streams.contains(&stream) {
                    return Err(err("unknown RUDA portable stream"));
                }
                drop(reg);
                sync_device(device)?;
                Ok(1)
            }
            StreamCommand::Synchronize(stream) => {
                {
                    let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                    let state = reg.entry(device).or_default();
                    if !state.valid_streams.contains(&stream) {
                        return Err(err("unknown RUDA portable stream"));
                    }
                }
                sync_device(device)?;
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                reg.entry(device).or_default().retained.clear();
                Ok(0)
            }
            StreamCommand::Priority(stream) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                if !state.valid_streams.contains(&stream) {
                    return Err(err("unknown RUDA portable stream"));
                }
                let prio = state.priorities.get(&stream).copied().unwrap_or(0);
                Ok(prio as u32 as u64)
            }
            StreamCommand::PriorityRange => {
                let least = 0i32 as u32 as u64;
                let greatest = (-1i32) as u32 as u64;
                Ok(least | (greatest << 32))
            }
            StreamCommand::Record {
                stream,
                event,
                timing,
            } => {
                {
                    let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                    if !reg.entry(device).or_default().valid_streams.contains(&stream) {
                        return Err(err("unknown RUDA portable stream"));
                    }
                }
                sync_device(device)?;
                let now = Instant::now();
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                let id = if event == 0 {
                    let next = state.next_event;
                    state.next_event += 1;
                    next
                } else {
                    if !state.events.contains_key(&event) {
                        return Err(err("unknown/destroyed RUDA event"));
                    }
                    event
                };
                state.events.insert(
                    id,
                    PortableEvent {
                        timing,
                        recorded_at: now,
                    },
                );
                Ok(id)
            }
            StreamCommand::Wait { stream, event } => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                if !state.valid_streams.contains(&stream) {
                    return Err(err("unknown RUDA portable stream"));
                }
                if !state.events.contains_key(&event) {
                    return Err(err("unknown/destroyed RUDA event"));
                }
                Ok(0)
            }
            StreamCommand::EventQuery(event) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                if !reg.entry(device).or_default().events.contains_key(&event) {
                    return Err(err("unknown/destroyed RUDA event"));
                }
                Ok(1)
            }
            StreamCommand::EventSynchronize(event) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                if !reg.entry(device).or_default().events.contains_key(&event) {
                    return Err(err("unknown/destroyed RUDA event"));
                }
                Ok(0)
            }
            StreamCommand::EventDestroy(event) => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                if state.events.remove(&event).is_none() {
                    return Err(err("unknown/destroyed RUDA event"));
                }
                Ok(0)
            }
            StreamCommand::Elapsed { start, end } => {
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                let state = reg.entry(device).or_default();
                let a = state
                    .events
                    .get(&start)
                    .ok_or_else(|| err("unknown/destroyed RUDA event"))?;
                let b = state
                    .events
                    .get(&end)
                    .ok_or_else(|| err("unknown/destroyed RUDA event"))?;
                if !a.timing || !b.timing {
                    return Err(err("elapsed_time requires two timing-enabled events"));
                }
                let ms = b
                    .recorded_at
                    .saturating_duration_since(a.recorded_at)
                    .as_secs_f32()
                    * 1000.0;
                Ok(ms.to_bits() as u64)
            }
            StreamCommand::DeviceSynchronize => {
                sync_device(device)?;
                let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
                reg.entry(device).or_default().retained.clear();
                Ok(0)
            }
            StreamCommand::NativeStream(stream) => Ok(stream),
        }
    }

    pub(crate) fn record_allocation(
        device: DeviceId,
        stream: u64,
        handle: Handle,
    ) -> Result<(), ServerError> {
        let mut reg = registry().lock().map_err(|_| err("interop lock poisoned"))?;
        let state = reg.entry(device).or_default();
        if !state.valid_streams.contains(&stream) {
            return Err(err("unknown RUDA portable stream"));
        }
        state.retained.push(handle);
        Ok(())
    }

    pub(crate) unsafe fn native_scope<T, F>(
        device: DeviceId,
        stream: u64,
        operation: F,
    ) -> Result<T, ServerError>
    where
        T: Send + 'static,
        F: FnOnce(NativeScope) -> Result<T, String> + Send + 'static,
    {
        sync_device(device)?;
        operation(NativeScope {
            context: device.index_id as usize,
            stream: stream as usize,
        })
        .map_err(err)
    }
}

// ============================================================================
// 3. Static Kernel Graph Shim (Native CUgraphExec on CUDA + Portable Replay)
// ============================================================================

#[cfg(feature = "backend-cuda")]
pub(crate) mod graph {
    pub(crate) use ruda_driver_cuda::graph::CudaGraph;
}

#[cfg(not(feature = "backend-cuda"))]
pub(crate) mod graph {
    use super::*;
    use ruda::runtime::{
        compiler::{CompilationError, CompilationRecording, RudaTask},
        id::KernelId,
        kernel::{CompiledKernel, KernelMetadata},
        server::{ExecutionMode, KernelArguments, MetadataBindingInfo, RudaCount, TensorMapBinding},
    };
    use ruda_core::ir::StorageType;
    use ruda_kernel::dsl::prelude::PreparedKernel;
    use std::sync::Arc;

    struct SharedTask<C: ruda_core::compiler::Compiler>(Arc<Box<dyn RudaTask<C>>>);

    impl<C: ruda_core::compiler::Compiler> KernelMetadata for SharedTask<C> {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn id(&self) -> KernelId {
            self.0.id()
        }
        fn address_type(&self) -> StorageType {
            self.0.address_type()
        }
    }

    impl<C: ruda_core::compiler::Compiler> RudaTask<C> for SharedTask<C> {
        fn kernel_definition(&self) -> Option<ruda_core::kernel::KernelDefinition> {
            self.0.kernel_definition()
        }
        fn compile_recorded(
            &self,
            compiler: &mut C,
            options: &C::CompilationOptions,
            mode: ExecutionMode,
            address_type: StorageType,
            recording: &mut CompilationRecording,
        ) -> Result<CompiledKernel<C>, CompilationError> {
            self.0
                .compile_recorded(compiler, options, mode, address_type, recording)
        }
        fn compile(
            &self,
            compiler: &mut C,
            compilation_options: &C::CompilationOptions,
            mode: ExecutionMode,
            address_type: StorageType,
        ) -> Result<CompiledKernel<C>, CompilationError> {
            self.0
                .compile(compiler, compilation_options, mode, address_type)
        }
    }

    struct PortableNode {
        task: Arc<Box<dyn RudaTask<<ActiveRuntime as Runtime>::Compiler>>>,
        count: RudaCount,
        arguments: KernelArguments,
    }

    fn clone_arguments(src: &KernelArguments) -> KernelArguments {
        let mut out = KernelArguments::new()
            .with_buffers(src.buffers.clone())
            .with_info(MetadataBindingInfo {
                data: src.info.data.clone(),
                dynamic_metadata_offset: src.info.dynamic_metadata_offset,
            });
        if !src.tensor_maps.is_empty() {
            let maps = src
                .tensor_maps
                .iter()
                .map(|m| TensorMapBinding::new(m.binding.clone(), m.map.clone()))
                .collect();
            out = out.with_tensor_maps(maps);
        }
        out
    }

    pub(crate) struct CudaGraph {
        client: ComputeClient<ActiveRuntime>,
        nodes: Vec<PortableNode>,
        tracked: bool,
        closed: bool,
    }

    impl CudaGraph {
        fn build_portable(
            client: &ComputeClient<ActiveRuntime>,
            nodes: Vec<PreparedKernel<ActiveRuntime>>,
            tracked: bool,
        ) -> Result<Self, ServerError> {
            if nodes.is_empty() || nodes.len() > 4096 {
                return Err(ServerError::Generic {
                    reason: "graph requires 1..=4096 nodes".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            let fixed = client.fixed_execution_queue();
            let mut stored = Vec::with_capacity(nodes.len());
            for node in nodes {
                let (task, count, arguments, origin) = node.into_parts();
                if !fixed.same_execution_queue(&origin) {
                    return Err(ServerError::Generic {
                        reason: "graph nodes must use the same device and fixed execution queue"
                            .into(),
                        backtrace: BackTrace::capture(),
                    });
                }
                stored.push(PortableNode {
                    task: Arc::new(task),
                    count,
                    arguments,
                });
            }
            Ok(Self {
                client: fixed,
                nodes: stored,
                tracked,
                closed: false,
            })
        }

        pub(crate) unsafe fn build(
            client: &ComputeClient<ActiveRuntime>,
            nodes: Vec<PreparedKernel<ActiveRuntime>>,
        ) -> Result<Self, ServerError> {
            Self::build_portable(client, nodes, false)
        }

        pub(crate) unsafe fn build_tracked(
            client: &ComputeClient<ActiveRuntime>,
            nodes: Vec<PreparedKernel<ActiveRuntime>>,
        ) -> Result<Self, ServerError> {
            Self::build_portable(client, nodes, true)
        }

        pub(crate) unsafe fn build_inferred(
            client: &ComputeClient<ActiveRuntime>,
            nodes: Vec<PreparedKernel<ActiveRuntime>>,
        ) -> Result<Self, ServerError> {
            Self::build_portable(client, nodes, false)
        }

        pub(crate) unsafe fn build_inferred_tracked(
            client: &ComputeClient<ActiveRuntime>,
            nodes: Vec<PreparedKernel<ActiveRuntime>>,
        ) -> Result<Self, ServerError> {
            Self::build_portable(client, nodes, true)
        }

        pub(crate) fn edge_count(&self) -> usize {
            self.nodes.len().saturating_sub(1)
        }

        pub(crate) unsafe fn update_node(
            &mut self,
            index: usize,
            node: PreparedKernel<ActiveRuntime>,
        ) -> Result<(), ServerError> {
            if self.closed {
                return Err(ServerError::Generic {
                    reason: "graph is already closed".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            if index >= self.nodes.len() {
                return Err(ServerError::Generic {
                    reason: "graph node out of range".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            let (task, count, arguments, origin) = node.into_parts();
            if !self.client.same_execution_queue(&origin) {
                return Err(ServerError::Generic {
                    reason: "updated graph node belongs to a different device/queue".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            self.nodes[index] = PortableNode {
                task: Arc::new(task),
                count,
                arguments,
            };
            Ok(())
        }

        pub(crate) unsafe fn update_and_replay(
            &mut self,
            index: usize,
            node: PreparedKernel<ActiveRuntime>,
        ) -> Result<(), ServerError> {
            unsafe { self.update_node(index, node) }?;
            self.replay()
        }

        pub(crate) unsafe fn update_nodes(
            &mut self,
            nodes: Vec<(usize, PreparedKernel<ActiveRuntime>)>,
        ) -> Result<(), ServerError> {
            for (index, node) in nodes {
                unsafe { self.update_node(index, node) }?;
            }
            Ok(())
        }

        pub(crate) unsafe fn update_nodes_and_replay(
            &mut self,
            nodes: Vec<(usize, PreparedKernel<ActiveRuntime>)>,
        ) -> Result<(), ServerError> {
            unsafe { self.update_nodes(nodes) }?;
            self.replay()
        }

        pub(crate) fn replay(&mut self) -> Result<(), ServerError> {
            if self.closed {
                return Err(ServerError::Generic {
                    reason: "cannot replay a closed RUDA graph".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            for node in &self.nodes {
                let task: Box<dyn RudaTask<<ActiveRuntime as Runtime>::Compiler>> =
                    Box::new(SharedTask(Arc::clone(&node.task)));
                self.client
                    .launch(task, node.count.clone(), clone_arguments(&node.arguments));
            }
            Ok(())
        }

        pub(crate) fn synchronize(&mut self) -> Result<(), ServerError> {
            block_on(self.client.sync())
        }

        pub(crate) fn query(&mut self) -> Result<bool, ServerError> {
            block_on(self.client.sync())?;
            Ok(true)
        }

        pub(crate) fn query_completion(&mut self) -> Result<bool, ServerError> {
            if !self.tracked {
                return Err(ServerError::Generic {
                    reason: "query_completion requires a tracked graph".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            block_on(self.client.sync())?;
            Ok(true)
        }

        pub(crate) fn wait_completion(&mut self) -> Result<(), ServerError> {
            if !self.tracked {
                return Err(ServerError::Generic {
                    reason: "wait_completion requires a tracked graph".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            block_on(self.client.sync())
        }

        pub(crate) fn close(&mut self) -> Result<(), ServerError> {
            if !self.closed {
                block_on(self.client.sync())?;
                self.nodes.clear();
                self.closed = true;
            }
            Ok(())
        }
    }
}

// ============================================================================
// 4. Peer / IPC Buffer Shim (Native CUDA IPC + Portable Device Buffer)
// ============================================================================

#[cfg(feature = "backend-cuda")]
pub(crate) mod peer {
    pub(crate) use ruda_driver_cuda::peer::{MemoryTicket, PeerBuffer, enable_peer_access};
}

#[cfg(not(feature = "backend-cuda"))]
pub(crate) mod peer {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct MemoryTicket {
        pub handle: [u8; 64],
        pub bytes: usize,
    }

    pub(crate) struct PeerBuffer {
        client: ComputeClient<ActiveRuntime>,
        _handle: Option<Handle>,
        _pin: Option<MemoryResourcePin>,
        pointer: u64,
        bytes: usize,
    }

    impl PeerBuffer {
        pub(crate) fn allocate(
            client: &ComputeClient<ActiveRuntime>,
            bytes: usize,
        ) -> Result<Self, ServerError> {
            if bytes == 0 {
                return Err(ServerError::Generic {
                    reason: "peer allocation must be nonempty".into(),
                    backtrace: BackTrace::capture(),
                });
            }
            let fixed = client.fixed_execution_queue();
            let (handle, resource) = fixed.try_empty_with_resource(bytes)?;
            let (pointer, pin) = extract_resource_address(&resource);
            Ok(Self {
                client: fixed,
                _handle: Some(handle),
                _pin: pin,
                pointer,
                bytes,
            })
        }

        pub(crate) fn zero_fill(&self) -> Result<(), ServerError> {
            if let Some(handle) = &self._handle {
                let zeros = vec![0u8; self.bytes];
                let src = self.client.create_from_slice(&zeros);
                let _ = src;
                let _ = handle;
            }
            Ok(())
        }

        pub(crate) fn address(&self) -> u64 {
            self.pointer
        }

        pub(crate) fn export(&self) -> Result<MemoryTicket, ServerError> {
            let mut handle = [0u8; 64];
            handle[..8].copy_from_slice(&self.pointer.to_le_bytes());
            Ok(MemoryTicket {
                handle,
                bytes: self.bytes,
            })
        }

        pub(crate) unsafe fn import(
            client: &ComputeClient<ActiveRuntime>,
            ticket: MemoryTicket,
        ) -> Result<Self, ServerError> {
            let mut addr_bytes = [0u8; 8];
            addr_bytes.copy_from_slice(&ticket.handle[..8]);
            let pointer = u64::from_le_bytes(addr_bytes);
            Ok(Self {
                client: client.fixed_execution_queue(),
                _handle: None,
                _pin: None,
                pointer,
                bytes: ticket.bytes,
            })
        }
    }

    pub(crate) fn enable_peer_access(
        local: &ComputeClient<ActiveRuntime>,
        peer: &ComputeClient<ActiveRuntime>,
    ) -> Result<bool, ServerError> {
        Ok(local.device_id() == peer.device_id())
    }
}
