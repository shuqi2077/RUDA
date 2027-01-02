use ruda_core::backtrace::BackTrace;
use ruda_kernel::dsl::server::IoError;
use ruda::runtime::storage::{ComputeStorage, StorageHandle, StorageId, StorageUtilization};
use cudarc::driver::DriverError;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
enum AllocationKind {
    Async,
    Sync,
    External,
}

/// Buffer storage for NVIDIA GPUs.
///
/// This struct manages memory resources for CUDA kernels, allowing them to be used as bindings
/// for launching kernels.
pub struct GpuStorage {
    memory: HashMap<StorageId, (cudarc::driver::sys::CUdeviceptr, AllocationKind)>,
    deallocations: Vec<StorageId>,
    ptr_bindings: PtrBindings,
    stream: cudarc::driver::sys::CUstream,
    mem_alignment: usize,
}

/// A GPU memory resource allocated for CUDA using [`GpuStorage`].
#[derive(Debug)]
pub struct GpuResource {
    pin: Option<ruda::runtime::memory_management::MemoryResourcePin>,
    /// The GPU memory pointer.
    pub ptr: u64,
    /// The CUDA binding pointer.
    pub binding: *mut std::ffi::c_void,
    /// The size of the resource.
    pub size: u64,
}

impl GpuResource {
    /// Retain the adaptive allocator's address lease for a foreign pointer owner.
    /// Fixed-pool resources do not require a lease.
    pub fn address_pin(&self) -> Option<ruda::runtime::memory_management::MemoryResourcePin> {
        self.pin.clone()
    }

    /// Creates a new [`GpuResource`].
    pub fn new(ptr: u64, binding: *mut std::ffi::c_void, size: u64) -> Self {
        Self { ptr, binding, size, pin: None }
    }
}

impl GpuStorage {
    /// Creates a new [`GpuStorage`] instance for the specified CUDA stream.
    ///
    /// # Arguments
    ///
    /// * `mem_alignment` - The memory alignment requirement in bytes.
    pub fn new(mem_alignment: usize, stream: cudarc::driver::sys::CUstream) -> Self {
        Self {
            memory: HashMap::new(),
            deallocations: Vec::new(),
            ptr_bindings: PtrBindings::new(),
            stream,
            mem_alignment,
        }
    }

    /// Wrap an externally owned CUDA device pointer without taking free ownership.
    ///
    /// # Safety
    /// For non-zero `size`, `ptr` must be a valid CUDA device address reachable
    /// in this device context that outlives every kernel launch and [`GpuResource`]
    /// referencing the returned handle.
    pub unsafe fn register_external(&mut self, ptr: u64, size: u64) -> Result<StorageHandle, IoError> {
        if size > 0 && ptr == 0 {
            return Err(IoError::Unknown {
                description: "external CUDA device pointer is null".into(),
                backtrace: BackTrace::capture(),
            });
        }
        let id = StorageId::new();
        self.memory.insert(id, (ptr, AllocationKind::External));
        Ok(StorageHandle::new(id, StorageUtilization { offset: 0, size }))
    }

    /// Deallocates buffers marked for deallocation.
    ///
    /// This method processes all pending deallocations by freeing the associated GPU memory.
    fn perform_deallocations(&mut self) {
        self.deallocations
            .drain(..)
            .filter_map(|id| self.memory.remove(&id))
            // SAFETY: Each `ptr` was obtained from a prior `malloc_async` or `malloc_sync`
            // call and has not been freed yet. The deallocation method matches the allocation kind.
            .for_each(|(ptr, kind)| unsafe {
                match kind {
                    AllocationKind::Async => {
                        let _ = cudarc::driver::result::free_async(ptr, self.stream);
                    }
                    AllocationKind::Sync => {
                        if let Err(e) = cudarc::driver::result::free_sync(ptr) {
                            eprintln!("CUDA free error: {}", e);
                        }
                    }
                    AllocationKind::External => {}
                }
            });
    }
}

// SAFETY: `GpuResource` contains CUDA device pointers that are safe to send between
// threads as long as proper stream synchronization is maintained by the caller.
unsafe impl Send for GpuResource {}
// SAFETY: `GpuStorage` is only accessed from one thread at a time via the `DeviceHandle`,
// which serializes all server access. The raw CUDA pointers it contains are never shared
// across threads without synchronization.
unsafe impl Send for GpuStorage {}

impl core::fmt::Debug for GpuStorage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuStorage").finish()
    }
}

/// Manages active CUDA buffer bindings in a ring buffer.
///
/// This ensures that pointers remain valid during kernel execution, preventing use-after-free errors.
struct PtrBindings {
    slots: Vec<cudarc::driver::sys::CUdeviceptr>,
    cursor: usize,
}

impl PtrBindings {
    /// Creates a new [`PtrBindings`] instance with a fixed-size ring buffer.
    fn new() -> Self {
        Self {
            // Binding slots are ordinary Rust integers even before registration.
            // Do not expose uninitialized elements by increasing a Vec's length.
            slots: vec![0; crate::device::CUDA_MAX_BINDINGS as usize],
            cursor: 0,
        }
    }

    /// Registers a new pointer in the ring buffer.
    ///
    /// # Arguments
    ///
    /// * `ptr` - The CUDA device pointer to register.
    ///
    /// # Returns
    ///
    /// A reference to the registered pointer.
    fn register(&mut self, ptr: u64) -> &u64 {
        self.slots[self.cursor] = ptr;
        let ptr_ref = self.slots.get(self.cursor).unwrap();

        self.cursor += 1;

        // Reset the cursor when the ring buffer is full.
        if self.cursor >= self.slots.len() {
            self.cursor = 0;
        }

        ptr_ref
    }
}

impl ComputeStorage for GpuStorage {
    type Resource = GpuResource;

    fn alignment(&self) -> usize {
        self.mem_alignment
    }

    fn get_pinned(&mut self, handle: &StorageHandle, binding: ruda::runtime::memory_management::ManagedMemoryBinding) -> Self::Resource {
        let mut resource = self.get(handle);
        resource.pin = Some(binding.pin());
        resource
    }

    fn supports_relocation(&self) -> bool { true }

    fn available_memory(&self) -> Option<u64> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: Both outputs are valid stack pointers; the server's CUDA context is current.
        let status = unsafe { cudarc::driver::sys::cuMemGetInfo_v2(&mut free, &mut total) };
        (status == cudarc::driver::sys::CUresult::CUDA_SUCCESS).then_some(free as u64)
    }

    fn relocation_barrier(&mut self) -> Result<(), IoError> {
        // All streams in this context, not just the allocator's stream, may
        // still have kernels or interop copies using the old addresses.
        let status = unsafe { cudarc::driver::sys::cuCtxSynchronize() };
        if status == cudarc::driver::sys::CUresult::CUDA_SUCCESS { Ok(()) }
        else { Err(crate::execution::status::io("cuCtxSynchronize relocation", DriverError(status))) }
    }

    fn relocation_copy(&mut self, source: &StorageHandle, target: &StorageHandle) -> Result<(), IoError> {
        let src = self.memory.get(&source.id).expect("relocation source").0 + source.offset();
        let dst = self.memory.get(&target.id).expect("relocation target").0 + target.offset();
        // The allocator holds both nonoverlapping reservations until completion.
        let status = unsafe { cudarc::driver::sys::cuMemcpyDtoDAsync_v2(dst, src, source.size() as usize, self.stream) };
        if status == cudarc::driver::sys::CUresult::CUDA_SUCCESS { Ok(()) }
        else { Err(crate::execution::status::io("cuMemcpyDtoDAsync relocation", DriverError(status))) }
    }

    fn relocation_complete(&mut self) -> Result<(), IoError> {
        let status = unsafe { cudarc::driver::sys::cuStreamSynchronize(self.stream) };
        if status == cudarc::driver::sys::CUresult::CUDA_SUCCESS { Ok(()) }
        else { Err(crate::execution::status::io("cuStreamSynchronize relocation", DriverError(status))) }
    }

    fn get(&mut self, handle: &StorageHandle) -> Self::Resource {
        let (ptr, _) = self
            .memory
            .get(&handle.id)
            .expect("Storage handle not found");

        let offset = handle.offset();
        let size = handle.size();
        let ptr = self.ptr_bindings.register(ptr + offset);

        GpuResource::new(
            *ptr,
            ptr as *const cudarc::driver::sys::CUdeviceptr as *mut std::ffi::c_void,
            size,
        )
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip(self, size))
    )]
    fn alloc(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();
        // SAFETY: Calling CUDA driver FFI to allocate device memory. First tries async
        // allocation on the stream; falls back to synchronous allocation if that fails.
        // The returned pointer is stored in `self.memory` and freed on deallocation.
        let ptr = unsafe { cudarc::driver::result::malloc_async(self.stream, size as usize) };
        let (ptr, kind) = match ptr {
            Ok(ptr) => (ptr, AllocationKind::Async),
            Err(error) if crate::execution::status::poisons_device(error.0) => {
                return Err(crate::execution::status::io("cuMemAllocAsync", error));
            }
            Err(_) => unsafe {
                match cudarc::driver::result::malloc_sync(size as usize) {
                    Ok(ptr) => (ptr, AllocationKind::Sync),
                    Err(DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) => {
                        return Err(IoError::BufferTooBig {
                            size,
                            backtrace: BackTrace::capture(),
                        });
                    }
                    Err(other) => {
                        return Err(crate::execution::status::io("cuMemAlloc", other));
                    }
                }
            },
        };

        self.memory.insert(id, (ptr, kind));
        Ok(StorageHandle::new(
            id,
            StorageUtilization { offset: 0, size },
        ))
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip(self)))]
    fn dealloc(&mut self, id: StorageId) {
        self.deallocations.push(id);
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip(self)))]
    fn flush(&mut self) {
        self.perform_deallocations();
    }
}


#[cfg(test)]
mod binding_safety_tests {
    use super::*;

    #[test]
    fn pointer_slots_are_initialized_before_registration() {
        let bindings = PtrBindings::new();
        assert!(!bindings.slots.is_empty());
        assert!(bindings.slots.iter().all(|&ptr| ptr == 0));
    }

    #[test]
    fn pointer_ring_wraps_without_moving_its_allocation() {
        let mut bindings = PtrBindings::new();
        let base = bindings.slots.as_ptr();
        let len = bindings.slots.len();
        for i in 0..(len * 2 + 1) {
            assert_eq!(*bindings.register(i as u64 + 1), i as u64 + 1);
            assert_eq!(bindings.slots.as_ptr(), base);
        }
        assert_eq!(bindings.cursor, 1);
    }
}
