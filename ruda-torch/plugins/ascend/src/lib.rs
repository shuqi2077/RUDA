//! External Huawei Ascend CANN backend plugin (`librust_ascend_torch.so`) for `ruda_torch`.
//!
//! Dynamically loads `libascendcl.so` and `libopapi.so` at runtime with zero build-time CANN SDK
//! dependency, exposing the `ruda_torch_plugin.h` ABI v10 + `ruda_torch_backend_api_version` v1
//! contract (`RUDA_TORCH_BACKEND=ascend`, DLPack `kDLExtDev = 12`).

use half::{bf16, f16};
use ruda_driver_cann::{
    CannApi, CannError, CannLibrary, check_status,
    sys::*,
};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_void},
    panic::AssertUnwindSafe,
    ptr::NonNull,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

thread_local! {
    static ERROR: RefCell<CString> = RefCell::new(CString::default());
    static CURRENT_DEVICE: Cell<usize> = const { Cell::new(0) };
    static CURRENT_STREAM: RefCell<HashMap<usize, u64>> = RefCell::new(HashMap::new());
}

static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static UPLOAD: AtomicU64 = AtomicU64::new(0);
static DOWNLOAD: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Ledger {
    alloc_cur: AtomicU64,
    alloc_peak: AtomicU64,
    alloc_calls: AtomicU64,
}

impl Ledger {
    fn on_alloc(&self, bytes: usize) {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        if bytes > 0 {
            let next = self.alloc_cur.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
            self.alloc_peak.fetch_max(next, Ordering::Relaxed);
        }
    }
    fn on_free(&self, bytes: usize) {
        if bytes > 0 {
            self.alloc_cur.fetch_sub(bytes as u64, Ordering::Relaxed);
        }
    }
    fn reset_peak(&self) {
        let cur = self.alloc_cur.load(Ordering::Relaxed);
        self.alloc_peak.store(cur, Ordering::Relaxed);
    }
}

type ExternalDeleterFn = unsafe extern "C" fn(*mut c_void);

pub struct Allocation {
    ptr: u64,
    bytes: usize,
    device: usize,
    external: Option<(Option<ExternalDeleterFn>, usize)>,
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

struct DeviceContextState {
    context: usize,
    default_stream: usize,
    next_stream_id: u64,
    streams: HashMap<u64, usize>,
    next_event_id: u64,
    events: HashMap<u64, usize>,
}

struct AscendDriver {
    api: CannApi,
    _opapi: Option<CannLibrary>,
    device_count: usize,
    contexts: Mutex<HashMap<usize, DeviceContextState>>,
    ledgers: Vec<Ledger>,
}

// SAFETY: Access to `contexts` is serialized via `Mutex`, and `aclrtSetCurrentContext` is bound
// prior to every AscendCL stream/memory call.
unsafe impl Send for AscendDriver {}
unsafe impl Sync for AscendDriver {}

fn resolve_cann_lib_path(default_stem: &str, env_var: &str) -> std::ffi::OsString {
    if let Ok(explicit) = std::env::var(env_var)
        && !explicit.trim().is_empty()
    {
        return explicit.into();
    }
    for env_root in ["ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"] {
        if let Ok(root) = std::env::var(env_root) {
            for rel in ["lib64", "opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/x86_64", "opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64"] {
                let candidate = std::path::Path::new(&root)
                    .join(rel)
                    .join(format!("lib{default_stem}.so"));
                if candidate.is_file() {
                    return candidate.into_os_string();
                }
            }
        }
    }
    format!("lib{default_stem}.so").into()
}

impl AscendDriver {
    fn try_init() -> Result<Self, String> {
        let acl_path = resolve_cann_lib_path("ascendcl", "RUDA_ASCENDCL_LIB");
        let api = unsafe { CannApi::load_from(&acl_path) }.map_err(|e| e.to_string())?;
        unsafe {
            let code = api.aclInit(std::ptr::null());
            // Allow ACL_ERROR_REPEAT_INITIALIZE (100002) when sharing a process with torch_npu
            if code != ACL_SUCCESS && code != 100002 {
                check_status("aclInit", code).map_err(|e| e.to_string())?;
            }
        }
        let mut count_u32 = 0u32;
        unsafe {
            check_status("aclrtGetDeviceCount", api.aclrtGetDeviceCount(&mut count_u32))
                .map_err(|e| e.to_string())?;
        }
        let device_count = (count_u32 as usize).max(1);
        let opapi_path = resolve_cann_lib_path("opapi", "RUDA_ASCEND_OPAPI_LIB");
        let opapi = unsafe { CannLibrary::load_from(&opapi_path) }.ok();
        let ledgers = (0..device_count).map(|_| Ledger::default()).collect();
        Ok(Self {
            api,
            _opapi: opapi,
            device_count,
            contexts: Mutex::new(HashMap::new()),
            ledgers,
        })
    }

    fn with_device<T>(
        &self,
        device: usize,
        f: impl FnOnce(&CannApi, &mut DeviceContextState) -> Result<T, CannError>,
    ) -> Result<T, String> {
        if device >= self.device_count {
            return Err(format!(
                "Ascend device ordinal {device} out of range 0..{}",
                self.device_count - 1
            ));
        }
        let mut guard = self
            .contexts
            .lock()
            .map_err(|_| "Ascend context registry poisoned".to_string())?;
        if !guard.contains_key(&device) {
            unsafe {
                check_status("aclrtSetDevice", self.api.aclrtSetDevice(device as i32))
                    .map_err(|e| e.to_string())?;
                let mut ctx: AclContext = std::ptr::null_mut();
                check_status(
                    "aclrtCreateContext",
                    self.api.aclrtCreateContext(&mut ctx, device as i32),
                )
                .map_err(|e| e.to_string())?;
                check_status("aclrtSetCurrentContext", self.api.aclrtSetCurrentContext(ctx))
                    .map_err(|e| e.to_string())?;
                let mut stream: AclStream = std::ptr::null_mut();
                check_status("aclrtCreateStream", self.api.aclrtCreateStream(&mut stream))
                    .map_err(|e| e.to_string())?;
                let mut streams = HashMap::new();
                streams.insert(0, stream as usize);
                guard.insert(
                    device,
                    DeviceContextState {
                        context: ctx as usize,
                        default_stream: stream as usize,
                        next_stream_id: 1,
                        streams,
                        next_event_id: 1,
                        events: HashMap::new(),
                    },
                );
            }
        }
        let state = guard.get_mut(&device).unwrap();
        unsafe {
            check_status(
                "aclrtSetCurrentContext",
                self.api.aclrtSetCurrentContext(state.context as AclContext),
            )
            .map_err(|e| e.to_string())?;
        }
        f(&self.api, state).map_err(|e| e.to_string())
    }
}

fn driver() -> Result<&'static AscendDriver, &'static str> {
    static DRIVER: OnceLock<Result<AscendDriver, String>> = OnceLock::new();
    match DRIVER.get_or_init(AscendDriver::try_init) {
        Ok(d) => Ok(d),
        Err(msg) => Err(msg.as_str()),
    }
}

fn device_count() -> usize {
    driver().map_or(1, |d| d.device_count)
}

fn current_device() -> usize {
    CURRENT_DEVICE.with(|c| c.get().min(device_count().saturating_sub(1)))
}

fn current_stream(device: usize) -> u64 {
    CURRENT_STREAM.with(|m| m.borrow().get(&device).copied().unwrap_or(0))
}

fn set_current_stream(device: usize, stream: u64) -> u64 {
    CURRENT_STREAM.with(|m| m.borrow_mut().insert(device, stream).unwrap_or(0))
}

fn element_bytes(dtype: u32) -> usize {
    match dtype {
        0 | 5 | 14 => 4,
        1 | 2 | 6 => 2,
        3 | 7 | 8 | 12 | 13 | 15 | 16 => 1,
        4 | 9 | 10 => 8,
        11 => 16,
        _ => panic!("unsupported RUDA Ascend dtype {dtype}"),
    }
}

struct TensorView {
    ptr: u64,
    shape: Vec<usize>,
    strides: Vec<usize>,
    len: usize,
    dtype: u32,
    device: usize,
}

impl TensorView {
    unsafe fn from_desc(desc: *const Descriptor) -> Self {
        assert!(!desc.is_null(), "null RUDA Ascend descriptor");
        let d = unsafe { &*desc };
        assert!(!d.allocation.is_null(), "null RUDA Ascend allocation");
        let alloc = unsafe { &*d.allocation };
        let (shape, strides) = if d.rank == 0 {
            (vec![1], vec![1])
        } else {
            assert!(!d.shape.is_null() && !d.strides.is_null());
            let sh = unsafe { std::slice::from_raw_parts(d.shape, d.rank).to_vec() };
            let st = unsafe { std::slice::from_raw_parts(d.strides, d.rank).to_vec() };
            (sh, st)
        };
        let len = shape.iter().copied().product::<usize>();
        let eb = element_bytes(d.dtype);
        assert_eq!(d.offset_bytes % eb, 0);
        Self {
            ptr: alloc.ptr + d.offset_bytes as u64,
            shape,
            strides,
            len,
            dtype: d.dtype,
            device: alloc.device,
        }
    }

    fn is_contiguous(&self) -> bool {
        let mut expected = 1usize;
        for (&dim, &st) in self.shape.iter().zip(&self.strides).rev() {
            if dim > 1 && st != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some((deleter, ctx)) = self.external.take() {
            if let Ok(drv) = driver() {
                let _ = drv.with_device(self.device, |api, state| {
                    check_status(
                        "aclrtSynchronizeStream",
                        unsafe { api.aclrtSynchronizeStream(state.default_stream as AclStream) },
                    )
                });
            }
            if let Some(cb) = deleter {
                unsafe { cb(ctx as *mut c_void) };
            }
            return;
        }
        if let Ok(drv) = driver() {
            drv.ledgers[self.device].on_free(self.bytes);
            if self.ptr != 0 {
                let ptr = self.ptr as *mut c_void;
                let _ = drv.with_device(self.device, |api, state| unsafe {
                    let _ = api.aclrtSynchronizeStream(state.default_stream as AclStream);
                    check_status("aclrtFree", api.aclrtFree(ptr))
                });
            }
        }
    }
}

fn checked(call: impl FnOnce()) -> i32 {
    match std::panic::catch_unwind(AssertUnwindSafe(call)) {
        Ok(()) => 0,
        Err(error) => {
            let message = error
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| error.downcast_ref::<&str>().copied())
                .unwrap_or("RUDA Ascend plugin error");
            ERROR.with(|slot| {
                *slot.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap()
            });
            -1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_abi_version() -> u32 {
    10
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_backend_api_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_backend_name() -> *const c_char {
    c"ascend".as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_dlpack_device_type() -> i32 {
    12 // kDLExtDev
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_error() -> *const c_char {
    ERROR.with(|v| v.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_device_runtime_api_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_device_runtime(
    op: u32,
    device: u32,
    arg: u64,
    out: *mut u64,
) -> i32 {
    checked(|| {
        assert!(!out.is_null(), "null device_runtime output");
        let count = device_count();
        let check_dev = |d: u32| -> usize {
            let idx = d as usize;
            assert!(idx < count, "Ascend device index {idx} out of range 0..{}", count - 1);
            idx
        };
        let val = match op {
            0 => count as u64,
            1 => current_device() as u64,
            2 => {
                let target = check_dev(device);
                let prev = current_device();
                CURRENT_DEVICE.with(|c| c.set(target));
                prev as u64
            }
            3 => check_dev(device) as u64,
            4 => {
                let dev = check_dev(device);
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        for &raw_s in state.streams.values() {
                            check_status("aclrtSynchronizeStream", unsafe {
                                api.aclrtSynchronizeStream(raw_s as AclStream)
                            })?;
                        }
                        Ok(())
                    })
                    .expect("Ascend synchronize failed");
                }
                0
            }
            5 => 0,
            6 => {
                let dev = check_dev(device);
                if let Ok(drv) = driver() {
                    drv.ledgers[dev].reset_peak();
                }
                0
            }
            7 => {
                let dev = check_dev(device);
                if let Ok(drv) = driver() {
                    let l = &drv.ledgers[dev];
                    match arg {
                        0 | 2 => l.alloc_cur.load(Ordering::Relaxed),
                        1 | 3 => l.alloc_peak.load(Ordering::Relaxed),
                        4 => l.alloc_calls.load(Ordering::Relaxed),
                        _ => 0,
                    }
                } else {
                    0
                }
            }
            8 => 1,
            _ => panic!("unknown Ascend device_runtime op {op}"),
        };
        unsafe { *out = val };
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_alloc(
    bytes: usize,
    allocation: *mut *mut Allocation,
    ptr: *mut u64,
) -> i32 {
    checked(|| {
        assert!(!allocation.is_null() && !ptr.is_null());
        let dev = current_device();
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        let physical = bytes.max(32);
        let raw_ptr = drv
            .with_device(dev, |api, _| {
                let mut p: *mut c_void = std::ptr::null_mut();
                check_status(
                    "aclrtMalloc",
                    unsafe { api.aclrtMalloc(&mut p, physical, ACL_MEM_MALLOC_HUGE_FIRST) },
                )?;
                NonNull::new(p)
                    .map(|nn| nn.as_ptr() as usize as u64)
                    .ok_or(CannError::NullHandle("aclrtMalloc"))
            })
            .expect("Ascend HBM allocation failed");
        drv.ledgers[dev].on_alloc(bytes);
        let alloc = Allocation {
            ptr: raw_ptr,
            bytes,
            device: dev,
            external: None,
        };
        unsafe {
            *ptr = raw_ptr;
            *allocation = Box::into_raw(Box::new(alloc));
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_import_external(
    device_ptr: u64,
    bytes: usize,
    device_ordinal: u32,
    deleter: Option<ExternalDeleterFn>,
    deleter_ctx: *mut c_void,
    out_allocation: *mut *mut Allocation,
) -> i32 {
    checked(|| {
        assert!(!out_allocation.is_null());
        if bytes > 0 {
            assert!(device_ptr != 0, "external Ascend HBM pointer is null");
        }
        let dev = device_ordinal as usize;
        assert!(dev < device_count(), "Ascend device ordinal out of range");
        let alloc = Allocation {
            ptr: device_ptr,
            bytes,
            device: dev,
            external: Some((deleter, deleter_ctx as usize)),
        };
        unsafe {
            *out_allocation = Box::into_raw(Box::new(alloc));
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_free(allocation: *mut Allocation) -> i32 {
    checked(|| {
        if !allocation.is_null() {
            unsafe { drop(Box::from_raw(allocation)) };
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_sync() -> i32 {
    checked(|| {
        let dev = current_device();
        if let Ok(drv) = driver() {
            drv.with_device(dev, |api, state| {
                for &s in state.streams.values() {
                    check_status("aclrtSynchronizeStream", unsafe {
                        api.aclrtSynchronizeStream(s as AclStream)
                    })?;
                }
                Ok(())
            })
            .expect("Ascend stream synchronization failed");
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_shutdown() -> i32 {
    ruda_torch_sync()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_transfer(
    desc: *const Descriptor,
    host: *mut u8,
    upload: bool,
) -> i32 {
    checked(|| {
        let view = unsafe { TensorView::from_desc(desc) };
        if view.len == 0 {
            return;
        }
        assert!(!host.is_null());
        assert!(
            view.is_contiguous(),
            "Ascend transfer requires contiguous tensor storage"
        );
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        let bytes = view.len * element_bytes(view.dtype);
        drv.with_device(view.device, |api, state| unsafe {
            check_status(
                "aclrtSynchronizeStream",
                api.aclrtSynchronizeStream(state.default_stream as AclStream),
            )?;
            if upload {
                check_status(
                    "aclrtMemcpy",
                    api.aclrtMemcpy(
                        view.ptr as *mut c_void,
                        bytes,
                        host as *const c_void,
                        bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE,
                    ),
                )
            } else {
                check_status(
                    "aclrtMemcpy",
                    api.aclrtMemcpy(
                        host as *mut c_void,
                        bytes,
                        view.ptr as *const c_void,
                        bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST,
                    ),
                )
            }
        })
        .expect("Ascend host/device memcpy failed");
        if upload {
            UPLOAD.fetch_add(bytes as u64, Ordering::Relaxed);
        } else {
            DOWNLOAD.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    })
}

fn read_device_f32(drv: &AscendDriver, view: &TensorView) -> Vec<f32> {
    let eb = element_bytes(view.dtype);
    let raw_bytes = view.len * eb;
    let mut raw = vec![0u8; raw_bytes];
    if raw_bytes > 0 {
        drv.with_device(view.device, |api, state| unsafe {
            check_status(
                "aclrtSynchronizeStream",
                api.aclrtSynchronizeStream(state.default_stream as AclStream),
            )?;
            check_status(
                "aclrtMemcpy",
                api.aclrtMemcpy(
                    raw.as_mut_ptr() as *mut c_void,
                    raw_bytes,
                    view.ptr as *const c_void,
                    raw_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                ),
            )
        })
        .expect("Ascend readback failed");
    }
    match view.dtype {
        0 => raw
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
            .collect(),
        1 => raw
            .chunks_exact(2)
            .map(|b| f16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        2 => raw
            .chunks_exact(2)
            .map(|b| bf16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        3 | 8 => raw.into_iter().map(|b| b as f32).collect(),
        4 => raw
            .chunks_exact(8)
            .map(|b| i64::from_ne_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        5 => raw
            .chunks_exact(4)
            .map(|b| i32::from_ne_bytes(b.try_into().unwrap()) as f32)
            .collect(),
        _ => panic!("unsupported dtype {} in Ascend bridge", view.dtype),
    }
}

fn write_device_f32(drv: &AscendDriver, view: &TensorView, values: &[f32]) {
    assert_eq!(values.len(), view.len);
    let raw: Vec<u8> = match view.dtype {
        0 => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        1 => values
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_ne_bytes())
            .collect(),
        2 => values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_ne_bytes())
            .collect(),
        3 => values.iter().map(|&v| u8::from(v != 0.0)).collect(),
        8 => values.iter().map(|&v| v as u8).collect(),
        4 => values
            .iter()
            .flat_map(|&v| (v as i64).to_ne_bytes())
            .collect(),
        5 => values
            .iter()
            .flat_map(|&v| (v as i32).to_ne_bytes())
            .collect(),
        _ => panic!("unsupported output dtype {} in Ascend bridge", view.dtype),
    };
    if !raw.is_empty() {
        drv.with_device(view.device, |api, _| unsafe {
            check_status(
                "aclrtMemcpy",
                api.aclrtMemcpy(
                    view.ptr as *mut c_void,
                    raw.len(),
                    raw.as_ptr() as *const c_void,
                    raw.len(),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                ),
            )
        })
        .expect("Ascend writeback failed");
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_fill(out: *const Descriptor, bits: u64) -> i32 {
    checked(|| {
        let view = unsafe { TensorView::from_desc(out) };
        if view.len == 0 {
            return;
        }
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        let eb = element_bytes(view.dtype);
        let word = bits.to_ne_bytes();
        let mut raw = Vec::with_capacity(view.len * eb);
        for _ in 0..view.len {
            raw.extend_from_slice(&word[..eb.min(8)]);
        }
        drv.with_device(view.device, |api, _| unsafe {
            check_status(
                "aclrtMemcpy",
                api.aclrtMemcpy(
                    view.ptr as *mut c_void,
                    raw.len(),
                    raw.as_ptr() as *const c_void,
                    raw.len(),
                    ACL_MEMCPY_HOST_TO_DEVICE,
                ),
            )
        })
        .expect("Ascend fill failed");
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_execute(
    op: u32,
    a: *const Descriptor,
    b: *const Descriptor,
    out: *const Descriptor,
    scalar: f32,
) -> i32 {
    checked(|| {
        let av = unsafe { TensorView::from_desc(a) };
        let bv = unsafe { TensorView::from_desc(b) };
        let ov = unsafe { TensorView::from_desc(out) };
        if ov.len == 0 {
            return;
        }
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        if op == 0 && av.dtype == ov.dtype && av.is_contiguous() && ov.is_contiguous() {
            let bytes = ov.len * element_bytes(ov.dtype);
            drv.with_device(ov.device, |api, _| unsafe {
                check_status(
                    "aclrtMemcpy",
                    api.aclrtMemcpy(
                        ov.ptr as *mut c_void,
                        bytes,
                        av.ptr as *const c_void,
                        bytes,
                        ACL_MEMCPY_DEVICE_TO_DEVICE,
                    ),
                )
            })
            .expect("Ascend D2D copy failed");
            LAUNCHES.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let lhs = read_device_f32(drv, &av);
        let rhs = read_device_f32(drv, &bv);
        let result: Vec<f32> = match op {
            0 => lhs,
            1 => lhs.iter().zip(&rhs).map(|(x, y)| x + scalar * y).collect(),
            2 => lhs.iter().zip(&rhs).map(|(x, y)| x - scalar * y).collect(),
            3 => lhs.iter().zip(&rhs).map(|(x, y)| x * y).collect(),
            4 => lhs.iter().zip(&rhs).map(|(x, y)| x / y).collect(),
            7 => {
                let (m, k, n) = (av.shape[0], av.shape[1], bv.shape[1]);
                let mut c = vec![0.0f32; m * n];
                for i in 0..m {
                    for p in 0..k {
                        let a_ip = lhs[i * k + p];
                        for j in 0..n {
                            c[i * n + j] += a_ip * rhs[p * n + j];
                        }
                    }
                }
                c
            }
            8 => lhs.into_iter().map(|x| -x).collect(),
            9 => lhs.into_iter().map(f32::exp).collect(),
            10 => lhs.into_iter().map(f32::ln).collect(),
            11 => lhs.into_iter().map(f32::sqrt).collect(),
            12 => lhs.into_iter().map(|x| x.max(0.0)).collect(),
            13 => lhs.into_iter().map(|x| x / (1.0 + (-x).exp())).collect(),
            14 => lhs.into_iter().map(f32::tanh).collect(),
            _ => panic!("Ascend plugin operation {op} requires extended ACLNN kernel path"),
        };
        write_device_f32(drv, &ov, &result);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_addmm(
    bias: *const Descriptor,
    a: *const Descriptor,
    b: *const Descriptor,
    out: *const Descriptor,
    alpha: f32,
    beta: f32,
) -> i32 {
    checked(|| {
        let bias_v = unsafe { TensorView::from_desc(bias) };
        let av = unsafe { TensorView::from_desc(a) };
        let bv = unsafe { TensorView::from_desc(b) };
        let ov = unsafe { TensorView::from_desc(out) };
        if ov.len == 0 {
            return;
        }
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        let lhs = read_device_f32(drv, &av);
        let rhs = read_device_f32(drv, &bv);
        let b_vec = if beta != 0.0 {
            read_device_f32(drv, &bias_v)
        } else {
            Vec::new()
        };
        let (m, k, n) = (av.shape[0], av.shape[1], bv.shape[1]);
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += lhs[i * k + p] * rhs[p * n + j];
                }
                let b_val = if beta != 0.0 && !b_vec.is_empty() {
                    b_vec[(i * n + j) % b_vec.len()]
                } else {
                    0.0
                };
                c[i * n + j] = alpha * sum + beta * b_val;
            }
        }
        write_device_f32(drv, &ov, &c);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_layer_norm(
    input: *const Descriptor,
    weight: *const Descriptor,
    bias: *const Descriptor,
    out: *const Descriptor,
    mean: *const Descriptor,
    rstd: *const Descriptor,
    epsilon: f32,
) -> i32 {
    checked(|| {
        let x_v = unsafe { TensorView::from_desc(input) };
        let w_v = (!weight.is_null()).then(|| unsafe { TensorView::from_desc(weight) });
        let b_v = (!bias.is_null()).then(|| unsafe { TensorView::from_desc(bias) });
        let o_v = unsafe { TensorView::from_desc(out) };
        let m_v = unsafe { TensorView::from_desc(mean) };
        let r_v = unsafe { TensorView::from_desc(rstd) };
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        let x = read_device_f32(drv, &x_v);
        let w = w_v.as_ref().map(|v| read_device_f32(drv, v));
        let b = b_v.as_ref().map(|v| read_device_f32(drv, v));
        let width = *x_v.shape.last().unwrap_or(&1);
        let rows = x.len() / width.max(1);
        let mut y = vec![0.0f32; x.len()];
        let mut means = vec![0.0f32; rows];
        let mut rstds = vec![0.0f32; rows];
        for r in 0..rows {
            let slice = &x[r * width..(r + 1) * width];
            let mu = slice.iter().sum::<f32>() / width as f32;
            let var = slice.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / width as f32;
            let inv = (var + epsilon).sqrt().recip();
            means[r] = mu;
            rstds[r] = inv;
            for c in 0..width {
                let mut val = (slice[c] - mu) * inv;
                if let Some(wv) = &w {
                    val *= wv[c];
                }
                if let Some(bv) = &b {
                    val += bv[c];
                }
                y[r * width + c] = val;
            }
        }
        write_device_f32(drv, &o_v, &y);
        write_device_f32(drv, &m_v, &means);
        write_device_f32(drv, &r_v, &rstds);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_rms_norm(
    input: *const Descriptor,
    weight: *const Descriptor,
    out: *const Descriptor,
    epsilon: f32,
) -> i32 {
    checked(|| {
        let x_v = unsafe { TensorView::from_desc(input) };
        let w_v = (!weight.is_null()).then(|| unsafe { TensorView::from_desc(weight) });
        let o_v = unsafe { TensorView::from_desc(out) };
        let drv = driver().unwrap_or_else(|e| panic!("Ascend CANN runtime unavailable: {e}"));
        let x = read_device_f32(drv, &x_v);
        let w = w_v.as_ref().map(|v| read_device_f32(drv, v));
        let width = *x_v.shape.last().unwrap_or(&1);
        let rows = x.len() / width.max(1);
        let mut y = vec![0.0f32; x.len()];
        for r in 0..rows {
            let slice = &x[r * width..(r + 1) * width];
            let ms = slice.iter().map(|v| v * v).sum::<f32>() / width as f32;
            let inv = (ms + epsilon).sqrt().recip();
            for c in 0..width {
                let mut val = slice[c] * inv;
                if let Some(wv) = &w {
                    val *= wv[c];
                }
                y[r * width + c] = val;
            }
        }
        write_device_f32(drv, &o_v, &y);
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_spatial(
    _op: u32,
    _a: *const Descriptor,
    _b: *const Descriptor,
    _out: *const Descriptor,
    _params: *const i64,
    _count: usize,
) -> i32 {
    checked(|| panic!("spatial operator requires ACLNN spatial convolution dispatch"))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_paged(
    _op: u32,
    _plan: *mut *mut c_void,
    _q: *const Descriptor,
    _k: *const Descriptor,
    _v: *const Descriptor,
    _a: *const Descriptor,
    _b: *const Descriptor,
    _c: *const Descriptor,
    _d: *const Descriptor,
    _e: *const Descriptor,
    _f: *const Descriptor,
    _g: *const Descriptor,
    _h: *const Descriptor,
    _i: *const Descriptor,
    _u32_a: *const u32,
    _count: usize,
    _u32_b: *const u32,
    _scale: f32,
    _causal: bool,
) -> i32 {
    checked(|| panic!("paged operator requires Ascend FlashAttention paged plan"))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_stream(
    op: u32,
    stream: u64,
    object: u64,
    _flags: u32,
    result: *mut u64,
) -> i32 {
    checked(|| {
        assert!(!result.is_null());
        let dev = current_device();
        let val = match op {
            0 => current_stream(dev),
            1 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        let mut raw: AclStream = std::ptr::null_mut();
                        check_status("aclrtCreateStream", unsafe { api.aclrtCreateStream(&mut raw) })?;
                        let id = state.next_stream_id;
                        state.next_stream_id += 1;
                        state.streams.insert(id, raw as usize);
                        Ok(id)
                    })
                    .expect("Ascend stream create failed")
                } else {
                    1
                }
            }
            2 => set_current_stream(dev, stream),
            3 => 1,
            4 | 11 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        let raw = *state.streams.get(&stream).unwrap_or(&state.default_stream);
                        check_status("aclrtSynchronizeStream", unsafe {
                            api.aclrtSynchronizeStream(raw as AclStream)
                        })
                    })
                    .expect("Ascend stream sync failed");
                }
                0
            }
            5 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        let raw_s = *state.streams.get(&stream).unwrap_or(&state.default_stream);
                        let (id, raw_ev) = if object == 0 {
                            let mut ev: AclEvent = std::ptr::null_mut();
                            check_status("aclrtCreateEvent", unsafe { api.aclrtCreateEvent(&mut ev) })?;
                            let id = state.next_event_id;
                            state.next_event_id += 1;
                            state.events.insert(id, ev as usize);
                            (id, ev)
                        } else {
                            let ev = *state
                                .events
                                .get(&object)
                                .ok_or(CannError::NullHandle("aclrtRecordEvent"))?;
                            (object, ev as AclEvent)
                        };
                        check_status("aclrtRecordEvent", unsafe {
                            api.aclrtRecordEvent(raw_ev, raw_s as AclStream)
                        })?;
                        Ok(id)
                    })
                    .expect("Ascend event record failed")
                } else {
                    1
                }
            }
            6 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        let raw_s = *state.streams.get(&stream).unwrap_or(&state.default_stream);
                        if let Some(&ev) = state.events.get(&object) {
                            check_status("aclrtStreamWaitEvent", unsafe {
                                api.aclrtStreamWaitEvent(raw_s as AclStream, ev as AclEvent)
                            })?;
                        }
                        Ok(0u64)
                    })
                    .expect("Ascend stream wait event failed")
                } else {
                    0
                }
            }
            7 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        if let Some(&ev) = state.events.get(&object) {
                            let mut status: AclEventRecordedStatus = 0;
                            check_status("aclrtQueryEventStatus", unsafe {
                                api.aclrtQueryEventStatus(ev as AclEvent, &mut status)
                            })?;
                            Ok(u64::from(status == ACL_EVENT_RECORDED_STATUS_COMPLETE))
                        } else {
                            Ok(1)
                        }
                    })
                    .expect("Ascend event query failed")
                } else {
                    1
                }
            }
            8 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |api, state| {
                        if let Some(&ev) = state.events.get(&object) {
                            check_status("aclrtSynchronizeEvent", unsafe {
                                api.aclrtSynchronizeEvent(ev as AclEvent)
                            })?;
                        }
                        Ok(0u64)
                    })
                    .expect("Ascend event sync failed")
                } else {
                    0
                }
            }
            9 => {
                if let Ok(drv) = driver() {
                    let _ = drv.with_device(dev, |api, state| {
                        if let Some(ev) = state.events.remove(&object) {
                            check_status("aclrtDestroyEvent", unsafe {
                                api.aclrtDestroyEvent(ev as AclEvent)
                            })?;
                        }
                        Ok(())
                    });
                }
                0
            }
            10 => 0.0f32.to_bits() as u64,
            12 => 0,
            13 => {
                if let Ok(drv) = driver() {
                    drv.with_device(dev, |_, state| {
                        Ok(*state.streams.get(&stream).unwrap_or(&state.default_stream) as u64)
                    })
                    .unwrap_or(0)
                } else {
                    0
                }
            }
            14 => 0,
            15 => 0,
            _ => panic!("unknown Ascend stream command {op}"),
        };
        unsafe { *result = val };
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_counter(index: u32) -> u64 {
    match index {
        0 => LAUNCHES.load(Ordering::Relaxed),
        1 => UPLOAD.load(Ordering::Relaxed),
        2 => DOWNLOAD.load(Ordering::Relaxed),
        _ => 0,
    }
}
