use ruda_core::future::block_on;
use half::{bf16, f16};
use ruda::runtime::server::Handle;
use ruda_kernel::dsl::prelude::*;
use std::{cell::RefCell, ffi::CString, panic::AssertUnwindSafe, sync::{OnceLock, atomic::{AtomicU64, Ordering}}};

mod backend_runtime;
pub(crate) type CudaRuntime = backend_runtime::ActiveRuntime;

mod abi;
mod allocation;
mod streams;
mod graph_contract;
mod graph_matmul;
mod graph_block_scale;
mod graph_fusion;
mod graph_layout_chain;
mod graph_softmax;
mod graph_norm;
mod graph_rotary;
mod graph_product_reduce;
mod graph_group_mask;
mod graph_transform;
mod segment_scan;
mod graph_reduce;
mod graph_index;
mod graph_factory;
mod layout_tiled;
mod static_graph;
mod tp_static_graph;
mod paged_graph;
mod operation_graph;
mod operation_pointwise;
mod operation_transform;
mod operation_reduce;
mod operation_scatter;
mod operation_sort;
mod ordering;
mod statistics;
mod paged;
mod dense_attention;
mod varlen_attention;
mod ring_attention;
mod scientific;
mod special;
mod gamma;
mod bessel;
mod elementary;
mod floating;
mod activation;
mod loss;
mod blas_bridge;
mod indexed_experts;
mod linalg_bridge;
mod fft_bridge;
mod vendor_bridge;
mod kernels;
mod strided_vector;
mod training;
mod rotary;
mod lora_epilogue;
mod router;
mod nf4;
mod sequence_training;
mod sequence_scan;
mod kda;
mod quantized;
mod float8;
mod float8_shard;
mod random;
mod random_extra;
mod random_base;
mod random_activation;
mod rnn_cell;
mod weight_norm;
mod foreach_unary;
mod foreach_copy;
mod foreach_binary;
mod foreach_ternary;
mod foreach_reduce;
mod vector_norm;
mod nan_log_reduce;
mod variance_reduce;
mod unique_ops;
mod mask_compact;
mod scatter_reduce_ops;
mod embedding_ops;
mod indexed_data;
mod indexed_write;
mod advanced_index;
mod logical_reduce;
mod product_reduce;
mod additive_reduce;
mod elementwise_extrema;
mod conditional_select;
mod predicate_ops;
mod arithmetic_ops;
mod division_ops;
mod power_log;
mod power_ops;
mod unary_basic;
mod exponential_ops;
mod trigonometric_ops;
mod inverse_trig;
mod logarithmic_ops;
mod kaiser_window;
mod rank_one;
mod linear_combination;
mod blas_accumulate;
mod dot_ops;
mod int_matmul;
mod scaled_matmul;
mod fp4_matmul;
mod fp4_mma;
mod grouped_matmul;
mod sparse_coo;
mod sparse_algebra;
mod sparse_product;
mod sparse_reduce;
mod sparse_softmax;
mod sparse_compressed;
mod sparse_blocks;
mod compressed_matmul;
mod sampled_matmul;
mod compressed_spgemm;
mod compressed_add;
mod compressed_reduce;
mod spmm_reduce;
mod sparse_triangular;
mod sparse_indexing;
mod sparse_batched_hybrid;
mod sparse_solve;
mod fake_quant_affine;
mod affine_quantized;
mod quantized_activation;
mod quantized_arithmetic;
mod quantized_extended;
mod quantized_normalization;
mod quantized_pooling;
mod quantized_linear;
mod quantized_convolution;
mod quantized_resize;
mod quantized_selection;
mod quantized_reduce;
mod quantized_index;
mod quantized_assignment;
mod quantized_embedding;
mod amp_ops;
mod fused_optim_ops;
mod multinomial_ops;
mod randperm_ops;
mod poisson_ops;
mod distribution_ops;
mod distribution_grad;
mod training_kernels;
mod matmul;
mod pointwise;
mod softmax;
mod normalization;
mod row_cached;
mod inference;
mod qwen_kernels;
mod qwen_graph;
mod qwen_flash;
mod qwen_prefill;
mod dash_moe_kernels;
mod dash_moe_graph;
mod attention_prefill;
mod attention_mma;
mod attention_wide;
mod normalization_ops;
mod pooling_ops;
mod padding_ops;
mod resize_ops;
mod grid_ops;
mod lanczos_ops;
mod rearrange_ops;
mod distance_ops;
mod embedding_bag_ops;
mod indexed_ops;
mod histogram_ops;
mod selection_ops;
mod ctc_ops;
mod margin_ops;
mod log_scan_ops;
mod segment_ops;
mod polynomial_ops;
mod gamma_extra;
mod math_extra;
mod complex_classify;
mod complex32_ops;
mod bitwise_ops;
mod ternary_ops;
mod membership_ops;
mod cumulative_ops;
mod activation_extra;
mod triangular_indices;
mod logspace;
mod primitives;
mod spatial;
mod spatial_direct;
mod spatial_gemm;
mod factories;
mod indexing;

thread_local! { static ERROR: RefCell<CString> = RefCell::new(CString::default()); }
static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static UPLOAD: AtomicU64 = AtomicU64::new(0);
static DOWNLOAD: AtomicU64 = AtomicU64::new(0);
// Cumulative dispatch/allocation counters, not peak memory or timing measurements.
static RUBLAS_CALLS: AtomicU64 = AtomicU64::new(0);
static SCALAR_MATMUL_CALLS: AtomicU64 = AtomicU64::new(0);
static DIRECT_POINTWISE_CALLS: AtomicU64 = AtomicU64::new(0);
static ADDMM_EPILOGUES: AtomicU64 = AtomicU64::new(0);
static ADDMM_WORKSPACE_BYTES: AtomicU64 = AtomicU64::new(0);
static LEGACY_FP32_TEMP_BYTES: AtomicU64 = AtomicU64::new(0);
static WARP_SOFTMAX_CALLS: AtomicU64 = AtomicU64::new(0);
static SCALAR_SOFTMAX_CALLS: AtomicU64 = AtomicU64::new(0);
static FUSED_LAYER_NORM_CALLS: AtomicU64 = AtomicU64::new(0);
static FUSED_RMS_NORM_CALLS: AtomicU64 = AtomicU64::new(0);
static ASYNC_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static TRUSTED_INDEX_CALLS: AtomicU64 = AtomicU64::new(0);
static STORAGE_REDUCTION_CALLS: AtomicU64 = AtomicU64::new(0);
static WARP_REDUCTION_CALLS: AtomicU64 = AtomicU64::new(0);

pub struct Allocation {
    handle: Handle,
    bytes: usize,
    device: usize,
    stream: u64,
    cross_stream: std::sync::atomic::AtomicBool,
    cached_block: Option<allocation::CachedBlock>,
    direct_reserved_bytes: usize,
    external_deleter: Option<allocation::ExternalDeleter>,
    _slab_lease: Option<std::sync::Arc<allocation::SlabReservation>>,
    _pin: Option<ruda::runtime::memory_management::MemoryResourcePin>,
}

#[repr(C)]
pub struct Descriptor {
    allocation: *const Allocation,
    offset_bytes: usize,
    rank: usize,
    shape: *const usize,
    strides: *const usize,
    dtype: u32,
}

#[derive(Clone)]
struct View { handle: Handle, shape: Vec<usize>, strides: Vec<usize>, len: usize, dtype: u32 }

fn element_bytes(dtype: u32) -> usize {
    match dtype { 0 | 5 | 14 => 4, 1 | 2 | 6 => 2, 3 | 7 | 8 | 12 | 13 | 15 | 16 => 1, 4 | 9 | 10 => 8, 11 => 16, _ => panic!("unsupported RUDA dtype") }
}

impl View {
    fn vector_rows(&self, broadcast: bool) -> bool {
        self.shape.last().is_some_and(|&size| size % 4 == 0)
            && self.strides.last().is_some_and(|&stride| stride == 1 || broadcast && stride == 0)
    }
    fn contiguous(&self) -> bool {
        let mut span=1usize;
        for (&size,&stride) in self.shape.iter().zip(&self.strides).rev() {
            if size>1 && stride!=span {return false;}
            span=span.checked_mul(size).expect("view stride overflow");
        }
        true
    }
    fn is_contiguous(&self) -> bool {
        let mut stride = 1usize;
        for (&size, &actual) in self.shape.iter().zip(&self.strides).rev() {
            if size > 1 && stride != actual { return false; }
            let Some(next) = stride.checked_mul(size) else { return false; };
            stride = next;
        }
        true
    }
    fn arg(&self) -> TensorArg<CudaRuntime> {
        unsafe { TensorArg::from_raw_parts(self.handle.clone(), self.strides.clone().into(), self.shape.clone().into()) }
    }
    fn array_arg(&self) -> ArrayArg<CudaRuntime> {
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.len) }
    }
    fn byte_view(&self) -> Self {
        let bytes = element_bytes(self.dtype);
        let mut shape = self.shape.clone();
        shape.push(bytes);
        let mut strides: Vec<usize> = self.strides.iter()
            .map(|stride| stride.checked_mul(bytes).expect("byte stride overflow")).collect();
        strides.push(1);
        Self { handle: self.handle.clone(), shape, strides,
            len: self.len.checked_mul(bytes).expect("byte length overflow"), dtype: 8 }
    }
    fn packed(handle: Handle, shape: Vec<usize>, dtype: u32) -> Self {
        let mut strides = vec![1; shape.len()];
        let mut len = 1;
        for dim in (0..shape.len()).rev() { strides[dim] = len; len *= shape[dim]; }
        Self { handle, shape, strides, len, dtype }
    }
}

fn visible_cuda_ordinals() -> &'static [usize] {
    static ORDINALS: OnceLock<Vec<usize>> = OnceLock::new();
    ORDINALS.get_or_init(|| {
        let env_val = std::env::var("RUDA_TORCH_DEVICE")
            .or_else(|_| std::env::var(backend_runtime::ENV_DEVICE_VAR));
        match env_val {
            Ok(value) => value
                .split(',')
                .filter(|part| !part.trim().is_empty())
                .map(|part| {
                    part.trim()
                        .parse::<usize>()
                        .expect("RUDA_TORCH_DEVICE must be nonnegative device ordinal(s)")
                })
                .collect(),
            Err(std::env::VarError::NotPresent) => backend_runtime::enumerate_ordinals(),
            Err(_) => panic!("RUDA_TORCH_DEVICE must be valid Unicode"),
        }
    })
}

fn device_count() -> usize {
    visible_cuda_ordinals().len().max(1)
}

thread_local! {
    static CURRENT_DEVICE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CLIENTS: RefCell<Vec<Option<ComputeClient<CudaRuntime>>>> = const { RefCell::new(Vec::new()) };
}

fn current_device_ordinal() -> usize {
    let idx = CURRENT_DEVICE.get();
    if idx < device_count() { idx } else { 0 }
}

fn set_current_device_ordinal(ordinal: usize) -> usize {
    let count = device_count();
    assert!(ordinal < count, "RUDA device index {ordinal} out of range 0..{}", count - 1);
    let previous = current_device_ordinal();
    CURRENT_DEVICE.set(ordinal);
    previous
}

fn physical_cuda_ordinal(logical: usize) -> usize {
    let ordinals = visible_cuda_ordinals();
    assert!(logical < ordinals.len(), "RUDA device index {logical} out of range 0..{}", ordinals.len() - 1);
    ordinals[logical]
}

fn cuda_device() -> backend_runtime::ActiveDevice {
    backend_runtime::device_for_physical(physical_cuda_ordinal(current_device_ordinal()))
}

fn client_for(logical: usize) -> ComputeClient<CudaRuntime> {
    let phys = physical_cuda_ordinal(logical);
    let mut c = CLIENTS.with(|slots| {
        let mut slots = slots.borrow_mut();
        if slots.len() <= logical {
            slots.resize(logical + 1, None);
        }
        if slots[logical].is_none() {
            slots[logical] = Some(backend_runtime::client_for_physical(phys));
        }
        slots[logical].as_ref().unwrap().clone()
    });
    streams::bind_for(logical, &mut c);
    c
}

fn client() -> ComputeClient<CudaRuntime> {
    client_for(current_device_ordinal())
}

fn sync(client: &ComputeClient<CudaRuntime>) { block_on(client.sync()).expect("RUDA CUDA synchronization failed"); }
fn async_dispatch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("RUDA_TORCH_ASYNC").as_deref() {
        Ok("0") | Ok("false") | Ok("no") | Ok("off") => false,
        Ok("1") | Ok("true") | Ok("yes") | Err(_) => true,
        _ => true,
    })
}
fn finish_dispatch(client: &ComputeClient<CudaRuntime>) {
    if async_dispatch_enabled() { ASYNC_DISPATCHES.fetch_add(1, Ordering::Relaxed); } else { sync(client); }
}
fn checked(call: impl FnOnce()) -> i32 {
    match std::panic::catch_unwind(AssertUnwindSafe(call)) {
        Ok(()) => 0,
        Err(error) => {
            let message = error.downcast_ref::<String>().map(String::as_str)
                .or_else(|| error.downcast_ref::<&str>().copied()).unwrap_or("RUDA native error");
            ERROR.with(|slot| *slot.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap());
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_error() -> *const std::ffi::c_char { ERROR.with(|v| v.borrow().as_ptr()) }

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_abi_version() -> u32 { 10 }

/// Additive real-power and typed quotient/modulus operation capability.
#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_math_api_version() -> u32 { 1 }

/// Optional process-local physical device ordinal query; errors use the existing bridge error channel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_cuda_device_index(index: *mut u32) -> i32 {
    checked(|| {
        assert!(!index.is_null(), "null device-index output");
        let phys = physical_cuda_ordinal(current_device_ordinal());
        let device = u32::try_from(phys).expect("device ordinal exceeds uint32");
        unsafe { *index = device; }
    })
}

/// Multi-backend identification and zero-copy external DLPack memory import API.
#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_backend_api_version() -> u32 { 1 }

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_backend_name() -> *const std::ffi::c_char {
    backend_runtime::BACKEND_NAME_CSTR.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_dlpack_device_type() -> i32 {
    backend_runtime::DLPACK_DEVICE_TYPE
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_import_external(
    ptr: u64,
    bytes: usize,
    device_ordinal: u32,
    deleter: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    deleter_ctx: *mut std::ffi::c_void,
    allocation: *mut *mut Allocation,
) -> i32 {
    checked(|| {
        assert!(!allocation.is_null(), "null external allocation output pointer");
        let dev = device_ordinal as usize;
        let count = device_count();
        assert!(dev < count, "RUDA device index {dev} out of range 0..{}", count - 1);
        let imported = unsafe {
            self::allocation::import_external(ptr, bytes, dev, deleter, deleter_ctx)
        };
        unsafe {
            *allocation = Box::into_raw(Box::new(imported));
        }
    })
}

/// Additive multi-device runtime, stream-ordered block cache, and memory ledger API.
#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_device_runtime_api_version() -> u32 { 1 }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_device_runtime(
    op: u32,
    device: u32,
    arg: u64,
    out: *mut u64,
) -> i32 {
    checked(|| {
        assert!(!out.is_null(), "null device_runtime output pointer");
        let check_dev = |d: u32| -> usize {
            let idx = d as usize;
            let count = device_count();
            assert!(idx < count, "RUDA device index {idx} out of range 0..{}", count - 1);
            idx
        };
        let value = match op {
            0 => device_count() as u64,
            1 => current_device_ordinal() as u64,
            2 => set_current_device_ordinal(check_dev(device)) as u64,
            3 => physical_cuda_ordinal(check_dev(device)) as u64,
            4 => {
                streams::device_sync_for(check_dev(device));
                0
            }
            5 => {
                let filter = if device == u32::MAX {
                    None
                } else {
                    Some(check_dev(device))
                };
                self::allocation::empty_cache(filter)
            }
            6 => {
                self::allocation::reset_peak_stats(check_dev(device));
                0
            }
            7 => self::allocation::memory_stat(check_dev(device), arg),
            8 => u64::from(async_dispatch_enabled()),
            _ => panic!("unknown RUDA device_runtime op {op}"),
        };
        unsafe { *out = value; }
    })
}

// All pointer arguments below are valid, aligned, and held alive by the in-process C++ adapter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_alloc(bytes: usize, allocation: *mut *mut Allocation, ptr: *mut u64) -> i32 {
    checked(|| {
        let client = client();
        if !async_dispatch_enabled() { sync(&client); }
        // Delegates client.get_resource(handle.clone()) pinning to allocation::allocate.
        let (value, address) = self::allocation::allocate(bytes);
        unsafe { *ptr = address; *allocation = Box::into_raw(Box::new(value)); }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_free(allocation: *mut Allocation) -> i32 {
    checked(|| { if !allocation.is_null() { unsafe { drop(Box::from_raw(allocation)); } } })
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_sync() -> i32 { checked(streams::device_sync) }

/// Finish native workers while the embedding process and its DLLs are still live.
#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_shutdown() -> i32 {
    checked(ruda_core::device::shutdown_device_services)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_fill(out: *const Descriptor, bits: u64) -> i32 {
    checked(|| {
        let out = unsafe { crate::abi::view(out) }.byte_view();
        if out.len == 0 { return; }
        let client = client();
        let count = u32::try_from(out.len.div_ceil(128)).expect("launch grid overflow");
        unsafe {
            kernels::fill_bytes::launch::<CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                out.arg(), bits as u32, (bits >> 32) as u32);
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    })
}

fn launch(op: u32, a: &View, b: &View, out: &View, scalar: f32) {
    if (109..=111).contains(&op) { inference::launch(op, a, b, out, scalar); return; }
    if out.len == 0 { return; }
    if op == 0 { convert(a, out); return; }
    if op != 108 && (matches!(a.dtype,9..=11|14) || matches!(b.dtype,9..=11|14) || matches!(out.dtype,9..=11|14)) {
        if (102..=106).contains(&op) { primitives::launch(op,a,b,out,scalar); }
        else { scientific::launch(op,a,b,out,scalar as f64); }
        finish_dispatch(&client());return;
    }
    if op == 108 {
        assert_eq!(a.dtype, b.dtype);
        let client = client();
        let count = u32::try_from(out.len.div_ceil(128)).expect("launch grid overflow");
        macro_rules! run {
            ($input:ty, $output:ty) => { kernels::arange::launch::<$input, $output, CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                a.arg(), b.arg(), out.arg()) };
        }
        unsafe {
            match out.dtype {
                0..=2 => {
                    assert_eq!(a.dtype, 0);
                    match out.dtype { 0 => run!(f32, f32), 1 => run!(f32, f16), 2 => run!(f32, bf16), _ => unreachable!() }
                }
                4..=8 => {
                    assert_eq!(a.dtype, 4);
                    match out.dtype {
                        4 => run!(i64, i64), 5 => run!(i64, i32), 6 => run!(i64, i16),
                        7 => run!(i64, i8), 8 => run!(i64, u8), _ => unreachable!()
                    }
                }
                9 => { assert_eq!(a.dtype,9); run!(f64,f64); }
                _ => panic!("unsupported RUDA arange dtype"),
            }
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if (89..=106).contains(&op) || (125..=128).contains(&op) { primitives::launch(op, a, b, out, scalar); return; }
    if (78..=88).contains(&op) {
        let client = client();
        let work = if op == 84 { out.len.checked_mul(element_bytes(out.dtype)).expect("byte length overflow") } else { out.len };
        let count = u32::try_from(work.div_ceil(128)).expect("launch grid overflow");
        unsafe {
            if op == 84 {
                assert_eq!(a.dtype, 3);
                assert_eq!(b.dtype, out.dtype);
                kernels::select_bytes::launch::<CudaRuntime>(
                    &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                    a.arg(), b.byte_view().arg(), out.byte_view().arg());
            } else if op >= 85 {
                assert_eq!((a.dtype, b.dtype, out.dtype), (3, 3, 3));
                kernels::logical::launch::<CudaRuntime>(
                    &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                    a.arg(), b.arg(), out.arg(), op);
            } else {
                assert_eq!(a.dtype, b.dtype);
                assert_eq!(out.dtype, 3);
                macro_rules! run {
                    ($dtype:ty) => { kernels::compare_float::launch::<$dtype, CudaRuntime>(
                        &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                        a.arg(), b.arg(), out.arg(), op) };
                }
                match a.dtype {
                    0 => run!(f32), 1 => run!(f16), 2 => run!(bf16),
                    3..=8 => kernels::compare_integer::launch::<CudaRuntime>(
                        &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                        a.byte_view().arg(), b.byte_view().arg(), out.arg(),
                        (4..=7).contains(&a.dtype), a.dtype == 3, op),
                    _ => panic!("unsupported RUDA comparison dtype"),
                }
            }
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    assert!(a.dtype <= 2 && b.dtype <= 2 && out.dtype <= 2,
        "this RUDA arithmetic kernel requires floating tensors");
    // Dispatch before the legacy whole-tensor FP32 staging path.
    if (31..=34).contains(&op) && a.dtype == b.dtype {
        softmax::launch(op, a, b, out, scalar as usize);
        return;
    }
    if op == 7 || op == 30 { matmul::launch(op, a, b, out); return; }
    if op == 6 || op == 107 {
        assert_eq!(a.dtype, out.dtype);
        if out.len == 0 { return; }
        let client = client();
        let packed = |view: &View| {
            let mut expected = 1usize;
            for (&dim, &stride) in view.shape.iter().zip(&view.strides).rev() {
                if dim > 1 && stride != expected { return false; }
                expected = expected.checked_mul(dim).expect("reduction stride overflow");
            }
            true
        };
        let last_axis = !a.shape.is_empty() && a.shape.last().copied().unwrap_or(0) > 0
            && a.shape.len() == out.shape.len()
            && out.shape.last() == Some(&1)
            && a.shape[..a.shape.len()-1] == out.shape[..out.shape.len()-1]
            && packed(a) && packed(out);
        macro_rules! launch {
            ($kernel:ident, $dtype:ty, $count:expr) => { kernels::$kernel::launch::<$dtype, $dtype, CudaRuntime>(
                &client, RudaCount::Static($count, 1, 1), RudaDim::new_1d(128), a.arg(), out.arg(), op == 107) };
        }
        if last_axis {
            let work = out.len.checked_mul(32).expect("reduction launch overflow");
            let count = u32::try_from(work.div_ceil(128)).expect("reduction launch grid overflow");
            unsafe { match a.dtype {
                0 => launch!(reduce_sum_last_warp, f32, count),
                1 => launch!(reduce_sum_last_warp, f16, count),
                2 => launch!(reduce_sum_last_warp, bf16, count), _ => unreachable!()
            } }
            WARP_REDUCTION_CALLS.fetch_add(1, Ordering::Relaxed);
        } else {
            let count = u32::try_from(out.len.div_ceil(128)).expect("reduction launch grid overflow");
            unsafe { match a.dtype {
                0 => launch!(reduce_sum_storage, f32, count),
                1 => launch!(reduce_sum_storage, f16, count),
                2 => launch!(reduce_sum_storage, bf16, count), _ => unreachable!()
            } }
            STORAGE_REDUCTION_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if matches!(op, 1..=5 | 8..=29 | 35..=57 | 62..=64 | 69..=72 | 121..=124) {
        pointwise::launch(op, a, b, out, scalar);
        return;
    }
    if (74..=77).contains(&op) {
        assert_eq!(a.dtype, out.dtype);
        let client = client();
        let count = u32::try_from(out.len.div_ceil(128)).expect("launch grid overflow");
        macro_rules! run {
            ($dtype:ty) => { kernels::adaptive_avg_pool::launch::<$dtype, CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                a.arg(), out.arg(), if op >= 76 { 3 } else { 2 }, op == 75 || op == 77) };
        }
        unsafe {
            match out.dtype {
                0 => run!(f32), 1 => run!(f16), 2 => run!(bf16),
                _ => panic!("unsupported RUDA pooling dtype"),
            }
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if (58..=61).contains(&op) || (65..=68).contains(&op) || op == 73 {
        assert_eq!(a.dtype, out.dtype);
        assert_eq!(b.dtype, out.dtype);
        let client = client();
        let count = u32::try_from(out.len.div_ceil(128)).expect("launch grid overflow");
        macro_rules! run {
            ($dtype:ty) => { kernels::storage_pointwise::launch::<$dtype, CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                a.arg(), b.arg(), out.arg(), scalar, op) };
        }
        unsafe {
            match out.dtype {
                0 => run!(f32), 1 => run!(f16), 2 => run!(bf16),
                _ => panic!("unsupported RUDA storage dtype"),
            }
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if a.dtype != 0 || b.dtype != 0 || out.dtype != 0 {
        let allocate = |v: &View| {
            let bytes = v.len.checked_mul(4).expect("size overflow").max(4);
            LEGACY_FP32_TEMP_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
            View::packed(client().empty(bytes), v.shape.clone(), 0)
        };
        let av = (a.dtype != 0).then(|| allocate(a));
        let bv = (b.dtype != 0).then(|| allocate(b));
        let ov = (out.dtype != 0).then(|| allocate(out));
        if op != 5 {
            if let Some(v) = &av { convert(a, v); }
            if let Some(v) = &bv { convert(b, v); }
        }
        if op == 28 || op == 29 || op == 49 || op == 54 || op == 56 || op == 63 || op == 72 {
            if let Some(v) = &ov { convert(out, v); }
        }
        launch(op, av.as_ref().unwrap_or(a), bv.as_ref().unwrap_or(b), ov.as_ref().unwrap_or(out), scalar);
        if let Some(v) = &ov { convert(v, out); }
        return;
    }
    let client = client();
    let work = if (31..=34).contains(&op) { out.len / out.shape[scalar as usize] } else { out.len };
    let count = u32::try_from(work.div_ceil(128)).expect("launch grid overflow");
    unsafe {
        match op {
            0..=5 | 8..=29 | 35..=57 | 62..=64 | 69..=72 => kernels::pointwise::launch::<f32, f32, f32, CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                a.arg(), b.arg(), out.arg(), scalar, op),
            6 => kernels::reduce::launch::<CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128), a.arg(), out.arg()),
            7 => kernels::matmul::launch::<CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128), a.arg(), b.arg(), out.arg()),
            30 => kernels::bmm::launch::<CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128), a.arg(), b.arg(), out.arg()),
            31..=34 => kernels::softmax::launch::<f32, f32, CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128), a.arg(), b.arg(), out.arg(),
                scalar as usize, op == 32 || op == 34, op >= 33),
            _ => panic!("unsupported RUDA operation {op}"),
        }
    }
    finish_dispatch(&client);
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

fn convert(a: &View, out: &View) {
    assert_eq!(a.shape, out.shape);
    if a.dtype == 16 || out.dtype == 16 { quantized::copy_fp4(a, out); return; }
    if out.len == 0 { return; }
    if matches!(a.dtype,12|13|15) || matches!(out.dtype,12|13|15) {
        quantized::convert(a,out);return;
    }
    if a.dtype >= 9 || out.dtype >= 9 { scientific::convert(a,out);finish_dispatch(&client());return; }
    let client = client();
    if let Some(prepared) = layout_tiled::prepare_copy(&client,a,out) {
        let (task,count,args,origin) = prepared.into_parts();
        origin.launch(task,count,args);
        finish_dispatch(&client);LAUNCHES.fetch_add(1,Ordering::Relaxed);return;
    }
    let contiguous_input = a.is_contiguous();
    let packed_rows = !contiguous_input
        && a.shape.last().is_some_and(|size| *size > 0 && size % 4 == 0)
        && a.strides.last() == Some(&1)
        && a.shape.iter().zip(&a.strides).take(a.shape.len().saturating_sub(1))
            .all(|(&size, &stride)| size <= 1 || stride % 4 == 0)
        && a.shape.iter().zip(&a.strides).try_fold(1usize, |span, (&size, &stride)| {
            size.saturating_sub(1).checked_mul(stride).and_then(|v| span.checked_add(v))
        }).is_some_and(|span| span <= u32::MAX as usize);
    if a.dtype <= 2 && out.dtype <= 2 && out.len % 4 == 0 && out.len <= u32::MAX as usize
        && (contiguous_input || packed_rows) && out.is_contiguous()
        && a.handle.offset_start.unwrap_or(0) % (4 * element_bytes(a.dtype)) as u64 == 0
        && out.handle.offset_start.unwrap_or(0) % (4 * element_bytes(out.dtype)) as u64 == 0
    {
        macro_rules! packed {
            ($i:ty, $o:ty) => { unsafe {
                if contiguous_input {
                    kernels::convert_contiguous::launch_unchecked::<$i, $o, CudaRuntime>(
                        &client, RudaCount::Static(out.len.div_ceil(512) as u32, 1, 1), RudaDim::new_1d(128),
                        primitives::tensor(a).into_array_arg(), primitives::tensor(out).into_array_arg());
                } else {
                    kernels::convert_rows::launch_unchecked::<$i, $o, CudaRuntime>(
                        &client, RudaCount::Static(out.len.div_ceil(512) as u32, 1, 1), RudaDim::new_1d(128),
                        a.arg(), primitives::tensor(out).into_array_arg());
                }
            } };
        }
        match (a.dtype, out.dtype) {
            (0, 0) => packed!(f32, f32), (0, 1) => packed!(f32, f16), (0, 2) => packed!(f32, bf16),
            (1, 0) => packed!(f16, f32), (1, 1) => packed!(f16, f16), (1, 2) => packed!(f16, bf16),
            (2, 0) => packed!(bf16, f32), (2, 1) => packed!(bf16, f16), (2, 2) => packed!(bf16, bf16),
            _ => unreachable!(),
        }
        finish_dispatch(&client);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let byte_work = a.dtype >= 3 && out.dtype >= 3;
    let vector = !byte_work && a.dtype != 3 && out.dtype != 3 && out.len >= 512
        && out.len % 4 == 0 && a.contiguous() && out.contiguous();
    if !vector && a.dtype <= 2 && out.dtype <= 2 && out.len >= 512 && out.len <= i32::MAX as usize
        && a.vector_rows(true) && out.vector_rows(false) {
        strided_vector::convert::launch::<CudaRuntime>(&client,
            RudaCount::Static((out.len / 4).div_ceil(128) as u32, 1, 1), RudaDim::new_1d(128),
            a.arg(), out.arg(), strided_vector::shape::<CudaRuntime>(&out.shape),
            a.strides.last() == Some(&0), strided_vector::storage(a.dtype), strided_vector::storage(out.dtype));
        finish_dispatch(&client);LAUNCHES.fetch_add(1, Ordering::Relaxed);return;
    }
    let work = if byte_work { out.len.checked_mul(element_bytes(out.dtype)).expect("byte length overflow") } else { out.len };
    let count = u32::try_from(work.div_ceil(128)).expect("launch grid overflow");
    macro_rules! run {
        ($i:ty, $o:ty) => { if vector {
            kernels::convert_vector::launch::<$i, $o, CudaRuntime>(
                &client, RudaCount::Static((out.len/4).div_ceil(128) as u32, 1, 1), RudaDim::new_1d(128), a.array_arg(), out.array_arg())
        } else { kernels::convert::launch::<$i, $o, CudaRuntime>(
            &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128), a.arg(), out.arg()) } };
    }
    if byte_work {
        unsafe {
            if a.dtype == out.dtype {
                kernels::copy_bytes::launch::<CudaRuntime>(
                    &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                    a.byte_view().arg(), out.byte_view().arg());
            } else {
                kernels::convert_integer::launch::<CudaRuntime>(
                    &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128),
                    a.byte_view().arg(), out.byte_view().arg(),
                    (4..=7).contains(&a.dtype), a.dtype == 3, out.dtype == 3);
            }
        }
    } else if a.dtype == 3 || out.dtype == 3 {
        macro_rules! boolean {
            ($kernel:ident, $dtype:ty) => { kernels::$kernel::launch::<$dtype, CudaRuntime>(
                &client, RudaCount::Static(count, 1, 1), RudaDim::new_1d(128), a.arg(), out.arg()) };
        }
        unsafe {
            match (a.dtype, out.dtype) {
                (0, 3) => boolean!(float_to_bool, f32),
                (1, 3) => boolean!(float_to_bool, f16),
                (2, 3) => boolean!(float_to_bool, bf16),
                (3, 0) => boolean!(bool_to_float, f32),
                (3, 1) => boolean!(bool_to_float, f16),
                (3, 2) => boolean!(bool_to_float, bf16),
                _ => panic!("unsupported RUDA bool conversion"),
            }
        }
    } else {
        macro_rules! convert_to {
            ($input:ty) => { match out.dtype {
                0 => run!($input, f32), 1 => run!($input, f16), 2 => run!($input, bf16),
                4 => run!($input, i64), 5 => run!($input, i32), 6 => run!($input, i16),
                7 => run!($input, i8), 8 => run!($input, u8),
                _ => panic!("unsupported RUDA conversion dtype"),
            } };
        }
        match a.dtype {
            0 => convert_to!(f32), 1 => convert_to!(f16), 2 => convert_to!(bf16),
            4 => convert_to!(i64), 5 => convert_to!(i32), 6 => convert_to!(i16),
            7 => convert_to!(i8), 8 => convert_to!(u8),
            _ => panic!("unsupported RUDA conversion dtype"),
        }
    }
    finish_dispatch(&client);
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_spatial(op: u32, a: *const Descriptor, b: *const Descriptor,
    out: *const Descriptor, params: *const i64, count: usize) -> i32 {
    checked(|| {
        assert!(!a.is_null() && !b.is_null() && !out.is_null() && !params.is_null());
        assert!(count <= 14);
        let (a, b, out, params) = unsafe {
            (crate::abi::view(a), crate::abi::view(b), crate::abi::view(out), crate::abi::slice(params, count))
        };
        spatial::launch(op, &a, &b, &out, params);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_layer_norm(
    input: *const Descriptor, weight: *const Descriptor, bias: *const Descriptor,
    out: *const Descriptor, mean: *const Descriptor, rstd: *const Descriptor, epsilon: f32,
) -> i32 {
    checked(|| {
        assert!(!input.is_null() && !out.is_null() && !mean.is_null() && !rstd.is_null());
        let input = unsafe { crate::abi::view(input) };
        let weight = (!weight.is_null()).then(|| unsafe { crate::abi::view(weight) });
        let bias = (!bias.is_null()).then(|| unsafe { crate::abi::view(bias) });
        let out = unsafe { crate::abi::view(out) };
        let mean = unsafe { crate::abi::view(mean) };
        let rstd = unsafe { crate::abi::view(rstd) };
        normalization::layer_norm(&input, weight.as_ref(), bias.as_ref(), &out, &mean, &rstd, epsilon);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_rms_norm(
    input: *const Descriptor, weight: *const Descriptor, out: *const Descriptor, epsilon: f32,
) -> i32 {
    checked(|| {
        assert!(!input.is_null() && !out.is_null());
        let input = unsafe { crate::abi::view(input) };
        let weight = (!weight.is_null()).then(|| unsafe { crate::abi::view(weight) });
        let out = unsafe { crate::abi::view(out) };
        normalization::rms_norm(&input, weight.as_ref(), &out, epsilon);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_execute(op: u32, a: *const Descriptor, b: *const Descriptor, out: *const Descriptor, scalar: f32) -> i32 {
    checked(|| {
        let (a, b, out) = unsafe { (crate::abi::view(a), crate::abi::view(b), crate::abi::view(out)) };
        match op {
            142 => {
                assert!(scalar>=0.0 && scalar.fract()==0.0);
                graph_index::cat(&a,&b,&out,scalar as usize);return;
            }
            109..=111 => { inference::launch(op, &a, &b, &out, scalar); return; }
            0..=4 | 8..=29 | 35..=73 => { assert_eq!(a.shape, out.shape); assert_eq!(b.shape, out.shape); }
            78..=97 | 121..=128 => { assert_eq!(a.shape, out.shape); assert_eq!(b.shape, out.shape); }
            98..=99 => {
                assert!(scalar >= 0.0 && scalar.fract() == 0.0 && (scalar as usize) < a.shape.len());
                let mut shape = a.shape.clone();
                shape[scalar as usize] = 1;
                assert_eq!(out.shape, shape);
            }
            100..=101 => {
                assert_eq!(a.shape, out.shape);
                assert!(scalar >= 0.0 && scalar.fract() == 0.0 && (scalar as usize) < a.shape.len());
            }
            102..=106 => {
                assert!(scalar >= 0.0 && scalar.fract() == 0.0 && (scalar as usize) < a.shape.len());
                let axis = scalar as usize;
                assert_eq!(a.shape.len(), out.shape.len());
                assert!(b.dtype == 4 || b.dtype == 5);
                if op >= 104 && a.len != 0 {
                    assert!(out.shape[axis] != 0, "RUDA index out of bounds");
                }
                if op == 102 || op == 104 || op == 106 {
                    assert_eq!(a.shape.len(), b.shape.len());
                    assert!(a.shape.iter().zip(&out.shape).enumerate().all(|(d, (x, y))| d == axis || x == y));
                    assert_eq!(b.shape, if op == 102 { &out.shape } else { &a.shape }.clone());
                } else {
                    assert_eq!(b.shape.len(), 1);
                    let mut expected = if op == 103 { a.shape.clone() } else { out.shape.clone() };
                    expected[axis] = b.len;
                    assert_eq!(expected, if op == 103 { &out.shape } else { &a.shape }.clone());
                }
            }
            5 => (),
            74..=77 => {
                let spatial = if op >= 76 { 3 } else { 2 };
                let rank = a.shape.len();
                assert!(rank == spatial + 1 || rank == spatial + 2);
                assert_eq!(rank, out.shape.len());
                assert_eq!(a.shape[..rank - spatial], out.shape[..rank - spatial]);
                assert!(a.shape[rank - spatial..].iter().all(|&size| size > 0));
                if op == 75 || op == 77 {
                    assert!(out.shape[rank - spatial..].iter().all(|&size| size > 0));
                }
            }
            6 | 107 => {
                assert_eq!(a.shape.len(), out.shape.len());
                assert!(a.shape.iter().zip(&out.shape).all(|(a, o)| *o == 1 || a == o));
            }
            108 => {
                assert_eq!(a.len, 1); assert_eq!(b.len, 1);
                assert_eq!(a.dtype, b.dtype);
            }
            7 => {
                assert_eq!(a.shape.len(), 2); assert_eq!(b.shape.len(), 2);
                assert_eq!(a.shape[1], b.shape[0]); assert_eq!(out.shape, [a.shape[0], b.shape[1]]);
            }
            30 => {
                assert_eq!(a.shape.len(), 3); assert_eq!(b.shape.len(), 3);
                assert_eq!(a.shape[0], b.shape[0]); assert_eq!(a.shape[2], b.shape[1]);
                assert_eq!(out.shape, [a.shape[0], a.shape[1], b.shape[2]]);
            }
            31..=34 => {
                assert_eq!(a.shape, out.shape); assert_eq!(b.shape, out.shape);
                assert!(scalar >= 0.0 && scalar.fract() == 0.0 && (scalar as usize) < a.shape.len());
            }
            _ => panic!("unsupported RUDA operation {op}"),
        }
        launch(op, &a, &b, &out, scalar);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_addmm(
    bias: *const Descriptor, a: *const Descriptor, b: *const Descriptor,
    out: *const Descriptor, alpha: f32, beta: f32,
) -> i32 {
    checked(|| {
        let (bias, a, b, out) = unsafe {
            (crate::abi::view(bias), crate::abi::view(a), crate::abi::view(b), crate::abi::view(out))
        };
        matmul::addmm(&bias, &a, &b, &out, alpha, beta);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_transfer(desc: *const Descriptor, host: *mut u8, upload: bool) -> i32 {
    checked(|| {
        let view = unsafe { crate::abi::view(desc) };
        if view.len == 0 { return; }
        assert!(!host.is_null());
        let client = client();
        let bytes = view.len.checked_mul(element_bytes(view.dtype)).expect("transfer size overflow");
        if upload {
            let input = client.create_from_slice(unsafe { crate::abi::slice(host, bytes) });
            let packed = View::packed(input, view.shape.clone(), view.dtype);
            launch(0, &packed, &packed, &view, 0.0);
            UPLOAD.fetch_add(bytes as u64, Ordering::Relaxed);
        } else {
            let packed = View::packed(client.empty(bytes), view.shape.clone(), view.dtype);
            launch(0, &view, &view, &packed, 0.0);
            let result = client.read_one(packed.handle).expect("RUDA GPU readback failed");
            unsafe { std::ptr::copy_nonoverlapping(result.as_ptr(), host, bytes); }
            DOWNLOAD.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_counter(index: u32) -> u64 {
    match index {
        0 => LAUNCHES.load(Ordering::Relaxed),
        1 => UPLOAD.load(Ordering::Relaxed),
        2 => DOWNLOAD.load(Ordering::Relaxed),
        3 => RUBLAS_CALLS.load(Ordering::Relaxed),
        4 => SCALAR_MATMUL_CALLS.load(Ordering::Relaxed),
        5 => DIRECT_POINTWISE_CALLS.load(Ordering::Relaxed),
        6 => ADDMM_EPILOGUES.load(Ordering::Relaxed),
        7 => ADDMM_WORKSPACE_BYTES.load(Ordering::Relaxed),
        8 => LEGACY_FP32_TEMP_BYTES.load(Ordering::Relaxed),
        9 => WARP_SOFTMAX_CALLS.load(Ordering::Relaxed),
        10 => SCALAR_SOFTMAX_CALLS.load(Ordering::Relaxed),
        11 => FUSED_LAYER_NORM_CALLS.load(Ordering::Relaxed),
        12 => TRUSTED_INDEX_CALLS.load(Ordering::Relaxed),
        13 => STORAGE_REDUCTION_CALLS.load(Ordering::Relaxed),
        14 => WARP_REDUCTION_CALLS.load(Ordering::Relaxed),
        15 => FUSED_RMS_NORM_CALLS.load(Ordering::Relaxed),
        16 => ASYNC_DISPATCHES.load(Ordering::Relaxed),
        17 => paged::SPLIT_CALLS.load(Ordering::Relaxed),
        18 => paged::WORKSPACE_ALLOCS.load(Ordering::Relaxed),
        19 => paged::WORKSPACE_BYTES.load(Ordering::Relaxed),
        20 => static_graph::BUILDS.load(Ordering::Relaxed),
        21 => static_graph::REPLAYS.load(Ordering::Relaxed),
        22 => static_graph::EAGER_RUNS.load(Ordering::Relaxed),
        23 => paged::BACKWARD_CALLS.load(Ordering::Relaxed),
        24 => paged::BACKWARD_HISTORY_BYTES.load(Ordering::Relaxed),
        25 => paged::BACKWARD_PLACEHOLDER_BYTES.load(Ordering::Relaxed),
        26 => paged::ORDERED_CALLS.load(Ordering::Relaxed),
        27 => paged::ORDERED_ALLOCS.load(Ordering::Relaxed),
        28 => paged::ORDERED_BYTES.load(Ordering::Relaxed),
        _ => 0,
    }
}

#[cfg(target_vendor = "apple")]
mod apple_mach_header_shim {
    /// Mach-O 64-bit header + `LC_UUID` load command satisfying `buildid::build_id()`
    /// when `ruda-torch-native` is linked as a `cdylib` (`-dynamiclib`).
    #[repr(C, align(8))]
    pub struct MachExecuteHeaderShim {
        pub magic: u32,
        pub cputype: i32,
        pub cpusubtype: i32,
        pub filetype: u32,
        pub ncmds: u32,
        pub sizeofcmds: u32,
        pub flags: u32,
        pub reserved: u32,
        pub cmd: u32,
        pub cmdsize: u32,
        pub uuid: [u8; 16],
    }

    #[unsafe(no_mangle)]
    #[allow(non_upper_case_globals)]
    pub static _mh_execute_header: MachExecuteHeaderShim = MachExecuteHeaderShim {
        magic: 0xfeed_facf,
        cputype: 0x0100_000c,
        cpusubtype: 0,
        filetype: 2,
        ncmds: 1,
        sizeofcmds: 24,
        flags: 0,
        reserved: 0,
        cmd: 0x1b,
        cmdsize: 24,
        uuid: *b"ruda-torch-0400\0",
    };
}

#[cfg(test)]
mod v14_gpu_tests;
#[cfg(test)]
mod v15_gpu_tests;
