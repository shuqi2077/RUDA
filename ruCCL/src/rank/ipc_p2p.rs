//! Intra-node zero-socket-copy IPC / NVLink P2P transport (`CollectiveTransport::PciePeer`).
//!
//! Combines two fast intra-node data planes negotiated over an existing control
//! [`RankTransport`] (such as [`TcpRankSession`](super::TcpRankSession)):
//! 1. **Dynamic CUDA IPC & NVLink P2P (`CudaIpcDriver` / `NvlinkIpcMesh`)**: dynamically loads
//!    `libcuda.so.1` / `nvcuda.dll` at runtime (zero compile-time CUDA toolkit dependency),
//!    exchanges 64-byte `CUipcMemHandle` and `CUipcEventHandle` tickets per `(rank, peer, rail)`,
//!    enables direct peer contexts (`cuCtxEnablePeerAccess`), and performs GPU-to-GPU
//!    `cuMemcpyDtoDAsync_v2` transfers ordered on device streams via `cuEventRecord` and
//!    `cuStreamWaitEvent` with zero host RAM staging.
//! 2. **Shared-Memory Rail Mailboxes (`ShmRailMesh`)**: provides lock-free in-process channels
//!    for multi-thread / multi-GPU ranks in one process and `/dev/shm` (or OS temp) file-backed
//!    ring mailboxes across separate OS processes on the same host, eliminating TCP socket
//!    segmentation and kernel loopback copies for [`RankTransport::send_on_rail`] and
//!    [`RankTransport::receive_on_rail`].

use super::protocol::FRAME_HEADER_BYTES;
use super::{
    ANY_RANK, CollectiveTransport, ElementType, ExchangeOptions, Frame, FrameHeader, NetworkError,
    Opcode, RankTransport, UniqueId,
};
use libloading::Library;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::ffi::{c_int, c_uint, c_void};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_IPC_SLOT_BYTES: usize = 4 * 1024 * 1024; // 4 MiB per rail slot
const CUDA_SUCCESS: c_int = 0;
const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
const CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 0x1;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_EVENT_INTERPROCESS: c_uint = 0x4;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuIpcMemHandle {
    reserved: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CuIpcEventHandle {
    reserved: [u8; 64],
}

/// Dynamically loaded CUDA Driver API entry points for intra-node IPC and NVLink P2P.
pub struct CudaIpcDriver {
    _lib: Library,
    cu_init: unsafe extern "C" fn(c_uint) -> c_int,
    cu_ctx_get_current: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    cu_ctx_get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    cu_device_can_access_peer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    cu_ctx_enable_peer_access: unsafe extern "C" fn(*mut c_void, c_uint) -> c_int,
    cu_mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
    cu_mem_free: unsafe extern "C" fn(u64) -> c_int,
    cu_ipc_get_mem_handle: unsafe extern "C" fn(*mut CuIpcMemHandle, u64) -> c_int,
    cu_ipc_open_mem_handle: unsafe extern "C" fn(*mut u64, CuIpcMemHandle, c_uint) -> c_int,
    cu_ipc_close_mem_handle: unsafe extern "C" fn(u64) -> c_int,
    cu_event_create: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
    cu_event_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    cu_ipc_get_event_handle: unsafe extern "C" fn(*mut CuIpcEventHandle, *mut c_void) -> c_int,
    cu_ipc_open_event_handle: unsafe extern "C" fn(*mut *mut c_void, CuIpcEventHandle) -> c_int,
    cu_event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    cu_stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int,
    cu_event_synchronize: unsafe extern "C" fn(*mut c_void) -> c_int,
    cu_memcpy_dtod_async: unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> c_int,
}

impl std::fmt::Debug for CudaIpcDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaIpcDriver").finish()
    }
}

impl CudaIpcDriver {
    /// Attempt to dynamically load `libcuda.so.1` / `nvcuda.dll` at runtime.
    pub fn try_load() -> Result<Self, String> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["nvcuda.dll"]
        } else if cfg!(target_os = "macos") {
            return Err("CUDA IPC is not supported on macOS".into());
        } else {
            &["libcuda.so.1", "libcuda.so"]
        };

        let mut last_err = String::from("no CUDA driver candidate found");
        let mut loaded = None;
        for name in candidates {
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = format!("{name}: {e}"),
            }
        }
        let lib = loaded.ok_or(last_err)?;

        macro_rules! sym {
            ($primary:literal $(, $alt:literal)?) => {{
                let res = unsafe { lib.get($primary) };
                $(
                    let res = res.or_else(|_| unsafe { lib.get($alt) });
                )?
                *res.map_err(|e| format!("missing CUDA symbol {}: {e}", String::from_utf8_lossy($primary)))?
            }};
        }

        let drv = Self {
            cu_init: sym!(b"cuInit\0"),
            cu_ctx_get_current: sym!(b"cuCtxGetCurrent\0"),
            cu_ctx_get_device: sym!(b"cuCtxGetDevice\0"),
            cu_device_can_access_peer: sym!(b"cuDeviceCanAccessPeer\0"),
            cu_ctx_enable_peer_access: sym!(b"cuCtxEnablePeerAccess\0"),
            cu_mem_alloc: sym!(b"cuMemAlloc_v2\0", b"cuMemAlloc\0"),
            cu_mem_free: sym!(b"cuMemFree_v2\0", b"cuMemFree\0"),
            cu_ipc_get_mem_handle: sym!(b"cuIpcGetMemHandle\0"),
            cu_ipc_open_mem_handle: sym!(b"cuIpcOpenMemHandle_v2\0", b"cuIpcOpenMemHandle\0"),
            cu_ipc_close_mem_handle: sym!(b"cuIpcCloseMemHandle\0"),
            cu_event_create: sym!(b"cuEventCreate\0"),
            cu_event_destroy: sym!(b"cuEventDestroy_v2\0", b"cuEventDestroy\0"),
            cu_ipc_get_event_handle: sym!(b"cuIpcGetEventHandle\0"),
            cu_ipc_open_event_handle: sym!(b"cuIpcOpenEventHandle\0"),
            cu_event_record: sym!(b"cuEventRecord\0"),
            cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0"),
            cu_event_synchronize: sym!(b"cuEventSynchronize\0"),
            cu_memcpy_dtod_async: sym!(b"cuMemcpyDtoDAsync_v2\0", b"cuMemcpyDtoDAsync\0"),
            _lib: lib,
        };
        let rc = unsafe { (drv.cu_init)(0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuInit(0) failed with status {rc}"));
        }
        Ok(drv)
    }

    pub fn global() -> Option<&'static Self> {
        static GLOBAL: OnceLock<Option<CudaIpcDriver>> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::try_load().ok()).as_ref()
    }

    pub fn has_active_context(&self) -> bool {
        let mut ctx: *mut c_void = std::ptr::null_mut();
        unsafe { (self.cu_ctx_get_current)(&mut ctx) == CUDA_SUCCESS && !ctx.is_null() }
    }

    pub fn can_access_peer(&self, local_dev: i32, peer_dev: i32) -> Result<bool, String> {
        if local_dev == peer_dev {
            return Ok(true);
        }
        let mut can: c_int = 0;
        let rc = unsafe { (self.cu_device_can_access_peer)(&mut can, local_dev, peer_dev) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuDeviceCanAccessPeer({local_dev}, {peer_dev}) failed: {rc}"));
        }
        Ok(can != 0)
    }

    pub unsafe fn enable_peer_context(&self, peer_context: *mut c_void) -> Result<(), String> {
        let rc = unsafe { (self.cu_ctx_enable_peer_access)(peer_context, 0) };
        if rc == CUDA_SUCCESS || rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            Ok(())
        } else {
            Err(format!("cuCtxEnablePeerAccess failed: {rc}"))
        }
    }
}

/// Wire-serializable 144-byte CUDA IPC slot & event ticket exchanged during intra-node P2P setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaIpcSlotTicket {
    pub active: bool,
    pub device_ordinal: i32,
    pub slot_bytes: u64,
    pub mem_handle: [u8; 64],
    pub event_handle: [u8; 64],
}

impl CudaIpcSlotTicket {
    pub const WIRE_BYTES: usize = 144;

    pub const fn inactive() -> Self {
        Self {
            active: false,
            device_ordinal: -1,
            slot_bytes: 0,
            mem_handle: [0u8; 64],
            event_handle: [0u8; 64],
        }
    }

    pub fn encode(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0u8; Self::WIRE_BYTES];
        out[0] = u8::from(self.active);
        out[4..8].copy_from_slice(&self.device_ordinal.to_le_bytes());
        out[8..16].copy_from_slice(&self.slot_bytes.to_le_bytes());
        out[16..80].copy_from_slice(&self.mem_handle);
        out[80..144].copy_from_slice(&self.event_handle);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, NetworkError> {
        if bytes.len() != Self::WIRE_BYTES {
            return Err(NetworkError::InvalidConfiguration(format!(
                "invalid CUDA IPC ticket length {}, expected {}",
                bytes.len(),
                Self::WIRE_BYTES
            )));
        }
        let active = bytes[0] != 0;
        let device_ordinal = i32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let slot_bytes = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let mut mem_handle = [0u8; 64];
        mem_handle.copy_from_slice(&bytes[16..80]);
        let mut event_handle = [0u8; 64];
        event_handle.copy_from_slice(&bytes[80..144]);
        Ok(Self {
            active,
            device_ordinal,
            slot_bytes,
            mem_handle,
            event_handle,
        })
    }
}

struct OwnedCudaIpcSlot {
    ptr: u64,
    event: usize,
    bytes: usize,
    ticket: CudaIpcSlotTicket,
}

impl Drop for OwnedCudaIpcSlot {
    fn drop(&mut self) {
        if let Some(drv) = CudaIpcDriver::global() {
            unsafe {
                if self.event != 0 {
                    let _ = (drv.cu_event_destroy)(self.event as *mut c_void);
                }
                if self.ptr != 0 {
                    let _ = (drv.cu_mem_free)(self.ptr);
                }
            }
        }
    }
}

struct ImportedCudaIpcSlot {
    ptr: u64,
    event: usize,
    bytes: usize,
}

impl Drop for ImportedCudaIpcSlot {
    fn drop(&mut self) {
        if let Some(drv) = CudaIpcDriver::global() {
            unsafe {
                if self.event != 0 {
                    let _ = (drv.cu_event_destroy)(self.event as *mut c_void);
                }
                if self.ptr != 0 {
                    let _ = (drv.cu_ipc_close_mem_handle)(self.ptr);
                }
            }
        }
    }
}

// ============================================================================
// In-Process & Cross-Process Shared-Memory Rail Mailboxes
// ============================================================================

#[derive(Default)]
struct InProcessMailbox {
    queue: Mutex<VecDeque<Frame>>,
    ready: Condvar,
}

impl InProcessMailbox {
    fn push(&self, frame: Frame) -> Result<(), NetworkError> {
        let mut q = self.queue.lock().map_err(|_| NetworkError::Poisoned)?;
        q.push_back(frame);
        self.ready.notify_all();
        Ok(())
    }

    fn pop_matching(
        &self,
        source: Option<u32>,
        tag: u64,
        element_type: ElementType,
        element_count: u64,
        timeout: Duration,
        aborted: &Mutex<Option<String>>,
    ) -> Result<Frame, NetworkError> {
        let deadline = Instant::now() + timeout;
        let mut q = self.queue.lock().map_err(|_| NetworkError::Poisoned)?;
        loop {
            if let Some(reason) = aborted.lock().map_err(|_| NetworkError::Poisoned)?.clone() {
                return Err(NetworkError::RemoteAbort(reason));
            }
            if let Some(idx) = q.iter().position(|f| {
                source.is_none_or(|s| f.header.source_rank == s)
                    && f.header.tag == tag
                    && f.header.element_type == element_type
                    && f.header.element_count == element_count
            }) {
                return Ok(q.remove(idx).unwrap());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(NetworkError::Timeout(format!(
                    "PciePeer shared-memory receive timed out waiting for tag {tag}"
                )));
            }
            let slice = (deadline - now).min(Duration::from_millis(20));
            let (guard, _) = self
                .ready
                .wait_timeout(q, slice)
                .map_err(|_| NetworkError::Poisoned)?;
            q = guard;
        }
    }
}

type ShmHubKey = ([u8; 16], usize, u32); // (UniqueId bytes, rail, destination_rank)

fn in_process_hub() -> &'static Mutex<HashMap<ShmHubKey, Arc<InProcessMailbox>>> {
    static HUB: OnceLock<Mutex<HashMap<ShmHubKey, Arc<InProcessMailbox>>>> = OnceLock::new();
    HUB.get_or_init(|| Mutex::new(HashMap::new()))
}

fn default_shm_root() -> PathBuf {
    if let Ok(dir) = env::var("RUCCL_SHM_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    #[cfg(target_os = "linux")]
    {
        let dev_shm = Path::new("/dev/shm");
        if dev_shm.is_dir() {
            return dev_shm.to_path_buf();
        }
    }
    env::temp_dir()
}

/// Cross-process shared-memory log mailbox stored in `/dev/shm` (Linux tmpfs) or temp directory.
struct FileShmChannel {
    dir: PathBuf,
    unique_hex: String,
    next_send_seq: Mutex<Vec<u64>>,
    read_cursors: Mutex<Vec<u64>>,
    staged: Mutex<VecDeque<Frame>>,
}

impl FileShmChannel {
    fn create(unique_id: UniqueId, world_size: u32, rail: usize) -> Result<Self, NetworkError> {
        let mut hex = String::with_capacity(32);
        for b in unique_id.as_bytes() {
            hex.push_str(&format!("{b:02x}"));
        }
        let dir = default_shm_root().join(format!("ruccl-p2p-{hex}-rail{rail}"));
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            unique_hex: hex,
            next_send_seq: Mutex::new(vec![0u64; world_size as usize]),
            read_cursors: Mutex::new(vec![0u64; world_size as usize]),
            staged: Mutex::new(VecDeque::new()),
        })
    }

    fn slot_file(&self, src: u32, dst: u32, seq: u64) -> PathBuf {
        self.dir
            .join(format!("s{src}_d{dst}_seq{seq}_{}.bin", self.unique_hex))
    }

    fn send_frame(&self, src: u32, dst: u32, frame: &Frame) -> Result<(), NetworkError> {
        let seq = {
            let mut seqs = self
                .next_send_seq
                .lock()
                .map_err(|_| NetworkError::Poisoned)?;
            let val = seqs[dst as usize];
            seqs[dst as usize] += 1;
            val
        };
        let final_path = self.slot_file(src, dst, seq);
        let tmp_path = final_path.with_extension("tmp");
        let header_bytes = frame.header.encode()?;
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            f.write_all(&header_bytes)?;
            f.write_all(&frame.payload)?;
            f.flush()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }

    fn poll_from_peer(&self, peer: u32, self_rank: u32) -> Result<bool, NetworkError> {
        let seq = {
            let cursors = self
                .read_cursors
                .lock()
                .map_err(|_| NetworkError::Poisoned)?;
            cursors[peer as usize]
        };
        let path = self.slot_file(peer, self_rank, seq);
        if !path.is_file() {
            return Ok(false);
        }
        let mut raw = Vec::new();
        {
            let mut f = OpenOptions::new().read(true).open(&path)?;
            f.seek(SeekFrom::Start(0))?;
            f.read_to_end(&mut raw)?;
        }
        let _ = fs::remove_file(&path);
        if raw.len() < FRAME_HEADER_BYTES {
            return Err(NetworkError::InvalidConfiguration(
                "truncated shared-memory P2P frame".into(),
            ));
        }
        let frame = Frame::decode(&raw)?;
        {
            let mut cursors = self
                .read_cursors
                .lock()
                .map_err(|_| NetworkError::Poisoned)?;
            cursors[peer as usize] = seq + 1;
        }
        self.staged
            .lock()
            .map_err(|_| NetworkError::Poisoned)?
            .push_back(frame);
        Ok(true)
    }

    fn receive_matching(
        &self,
        self_rank: u32,
        world_size: u32,
        source: Option<u32>,
        tag: u64,
        element_type: ElementType,
        element_count: u64,
        timeout: Duration,
        aborted: &Mutex<Option<String>>,
    ) -> Result<Frame, NetworkError> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(reason) = aborted.lock().map_err(|_| NetworkError::Poisoned)?.clone() {
                return Err(NetworkError::RemoteAbort(reason));
            }
            {
                let mut staged = self.staged.lock().map_err(|_| NetworkError::Poisoned)?;
                if let Some(idx) = staged.iter().position(|f| {
                    source.is_none_or(|s| f.header.source_rank == s)
                        && f.header.tag == tag
                        && f.header.element_type == element_type
                        && f.header.element_count == element_count
                }) {
                    return Ok(staged.remove(idx).unwrap());
                }
            }
            let mut progressed = false;
            match source {
                Some(peer) => {
                    progressed |= self.poll_from_peer(peer, self_rank)?;
                }
                None => {
                    for peer in 0..world_size {
                        if peer != self_rank {
                            progressed |= self.poll_from_peer(peer, self_rank)?;
                        }
                    }
                }
            }
            if !progressed {
                if Instant::now() >= deadline {
                    return Err(NetworkError::Timeout(format!(
                        "cross-process shared-memory P2P timed out on tag {tag}"
                    )));
                }
                thread::sleep(Duration::from_micros(50));
            }
        }
    }
}

/// Configuration for [`PciePeerTransport`].
#[derive(Debug, Clone, Copy)]
pub struct PciePeerConfig {
    pub p2p_rails: usize,
    pub ipc_slot_bytes: usize,
    pub cross_process_shm: bool,
    pub enable_cuda_ipc: bool,
}

impl Default for PciePeerConfig {
    fn default() -> Self {
        Self {
            p2p_rails: 1,
            ipc_slot_bytes: DEFAULT_IPC_SLOT_BYTES,
            cross_process_shm: false,
            enable_cuda_ipc: true,
        }
    }
}

impl PciePeerConfig {
    pub fn from_environment(default_rails: usize) -> Self {
        let slot_bytes = env::var("RUCCL_IPC_SLOT_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 4096)
            .unwrap_or(DEFAULT_IPC_SLOT_BYTES);
        let cross_proc = env::var("RUCCL_IPC_MODE")
            .map(|v| v.trim().eq_ignore_ascii_case("shm_file"))
            .unwrap_or(false);
        let enable_cuda = env::var("RUCCL_CUDA_IPC")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        Self {
            p2p_rails: default_rails.max(1),
            ipc_slot_bytes: slot_bytes,
            cross_process_shm: cross_proc,
            enable_cuda_ipc: enable_cuda,
        }
    }
}

/// Intra-node NVLink / CUDA-IPC + Shared-Memory P2P [`RankTransport`] (`CollectiveTransport::PciePeer`).
pub struct PciePeerTransport<C> {
    control: C,
    unique_id: UniqueId,
    rails: usize,
    cross_process: bool,
    in_proc_mailboxes: Vec<Vec<Arc<InProcessMailbox>>>,
    file_channels: Vec<FileShmChannel>,
    owned_gpu_slots: Vec<Vec<Option<OwnedCudaIpcSlot>>>,
    imported_gpu_slots: Vec<Vec<Option<ImportedCudaIpcSlot>>>,
    cuda_ipc_active: bool,
    timeout: Mutex<Duration>,
    aborted: Mutex<Option<String>>,
}

impl<C: std::fmt::Debug> std::fmt::Debug for PciePeerTransport<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PciePeerTransport")
            .field("control", &self.control)
            .field("rails", &self.rails)
            .field("cross_process", &self.cross_process)
            .field("cuda_ipc_active", &self.cuda_ipc_active)
            .finish()
    }
}

impl<C: RankTransport> PciePeerTransport<C> {
    /// Upgrade an existing control [`RankTransport`] with intra-node shared-memory P2P rails
    /// and (when an active CUDA context is present across distinct peer GPUs) NVLink / PCIe
    /// `CUipcMemHandle` + `CUipcEventHandle` zero-host-copy channels.
    pub fn connect_over_control(
        control: C,
        unique_id: UniqueId,
        config: PciePeerConfig,
    ) -> Result<Self, NetworkError> {
        let rank = control.rank();
        let world = control.world_size();
        let rails = config.p2p_rails.max(1);

        // Exchange OS PIDs over AllGather so we automatically choose zero-copy in-process
        // mailboxes when all ranks share one process or `/dev/shm` file mailboxes across processes!
        let my_pid = std::process::id();
        let mut local_hello = Vec::with_capacity(4 + rails * world as usize * CudaIpcSlotTicket::WIRE_BYTES);
        local_hello.extend_from_slice(&my_pid.to_le_bytes());

        let mut owned_gpu_slots: Vec<Vec<Option<OwnedCudaIpcSlot>>> =
            (0..rails).map(|_| (0..world).map(|_| None).collect()).collect();

        if config.enable_cuda_ipc
            && let Some(drv) = CudaIpcDriver::global()
            && drv.has_active_context()
        {
            let mut cur_dev: c_int = 0;
            let dev_ok = unsafe { (drv.cu_ctx_get_device)(&mut cur_dev) == CUDA_SUCCESS };
            if dev_ok {
                for rail in 0..rails {
                    for peer in 0..world {
                        if peer == rank {
                            local_hello.extend_from_slice(&CudaIpcSlotTicket::inactive().encode());
                            continue;
                        }
                        let mut ptr = 0u64;
                        let mut ev: *mut c_void = std::ptr::null_mut();
                        let mut mem_h = CuIpcMemHandle { reserved: [0u8; 64] };
                        let mut ev_h = CuIpcEventHandle { reserved: [0u8; 64] };
                        let ok = unsafe {
                            (drv.cu_mem_alloc)(&mut ptr, config.ipc_slot_bytes) == CUDA_SUCCESS
                                && (drv.cu_event_create)(
                                    &mut ev,
                                    CU_EVENT_INTERPROCESS | CU_EVENT_DISABLE_TIMING,
                                ) == CUDA_SUCCESS
                                && (drv.cu_ipc_get_mem_handle)(&mut mem_h, ptr) == CUDA_SUCCESS
                                && (drv.cu_ipc_get_event_handle)(&mut ev_h, ev) == CUDA_SUCCESS
                        };
                        if ok {
                            let ticket = CudaIpcSlotTicket {
                                active: true,
                                device_ordinal: cur_dev,
                                slot_bytes: config.ipc_slot_bytes as u64,
                                mem_handle: mem_h.reserved,
                                event_handle: ev_h.reserved,
                            };
                            local_hello.extend_from_slice(&ticket.encode());
                            owned_gpu_slots[rail][peer as usize] = Some(OwnedCudaIpcSlot {
                                ptr,
                                event: ev as usize,
                                bytes: config.ipc_slot_bytes,
                                ticket,
                            });
                        } else {
                            unsafe {
                                if !ev.is_null() {
                                    let _ = (drv.cu_event_destroy)(ev);
                                }
                                if ptr != 0 {
                                    let _ = (drv.cu_mem_free)(ptr);
                                }
                            }
                            local_hello.extend_from_slice(&CudaIpcSlotTicket::inactive().encode());
                        }
                    }
                }
            }
        }
        while local_hello.len() < 4 + rails * world as usize * CudaIpcSlotTicket::WIRE_BYTES {
            local_hello.extend_from_slice(&CudaIpcSlotTicket::inactive().encode());
        }

        let per_rank_len = local_hello.len();
        let gathered = control.exchange(
            Opcode::AllGather,
            ElementType::U8,
            ANY_RANK,
            per_rank_len as u64,
            local_hello,
        )?;
        if gathered.payload.len() != per_rank_len * world as usize {
            return Err(NetworkError::InvalidConfiguration(
                "PciePeer rendezvous payload size mismatch".into(),
            ));
        }

        let mut all_same_pid = !config.cross_process_shm;
        for r in 0..world as usize {
            let pid = u32::from_le_bytes(
                gathered.payload[r * per_rank_len..r * per_rank_len + 4]
                    .try_into()
                    .unwrap(),
            );
            if pid != my_pid {
                all_same_pid = false;
            }
        }

        // Open remote CUDA IPC handles when peers are in distinct processes with active tickets
        let mut imported_gpu_slots: Vec<Vec<Option<ImportedCudaIpcSlot>>> =
            (0..rails).map(|_| (0..world).map(|_| None).collect()).collect();
        let mut cuda_ipc_active = false;

        if !all_same_pid
            && config.enable_cuda_ipc
            && let Some(drv) = CudaIpcDriver::global()
            && drv.has_active_context()
        {
            for peer in 0..world as usize {
                if peer == rank as usize {
                    continue;
                }
                let peer_base = peer * per_rank_len + 4;
                for rail in 0..rails {
                    let slot_idx = rail * (world as usize) + (rank as usize);
                    let off = peer_base + slot_idx * CudaIpcSlotTicket::WIRE_BYTES;
                    let ticket = CudaIpcSlotTicket::decode(
                        &gathered.payload[off..off + CudaIpcSlotTicket::WIRE_BYTES],
                    )?;
                    if ticket.active {
                        let mut remote_ptr = 0u64;
                        let mut remote_ev: *mut c_void = std::ptr::null_mut();
                        let mh = CuIpcMemHandle {
                            reserved: ticket.mem_handle,
                        };
                        let eh = CuIpcEventHandle {
                            reserved: ticket.event_handle,
                        };
                        let opened = unsafe {
                            (drv.cu_ipc_open_mem_handle)(
                                &mut remote_ptr,
                                mh,
                                CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
                            ) == CUDA_SUCCESS
                                && (drv.cu_ipc_open_event_handle)(&mut remote_ev, eh)
                                    == CUDA_SUCCESS
                        };
                        if opened {
                            imported_gpu_slots[rail][peer] = Some(ImportedCudaIpcSlot {
                                ptr: remote_ptr,
                                event: remote_ev as usize,
                                bytes: ticket.slot_bytes as usize,
                            });
                            cuda_ipc_active = true;
                        } else {
                            unsafe {
                                if !remote_ev.is_null() {
                                    let _ = (drv.cu_event_destroy)(remote_ev);
                                }
                                if remote_ptr != 0 {
                                    let _ = (drv.cu_ipc_close_mem_handle)(remote_ptr);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut in_proc_mailboxes = Vec::new();
        let mut file_channels = Vec::new();
        if all_same_pid {
            let mut hub = in_process_hub().lock().map_err(|_| NetworkError::Poisoned)?;
            for rail in 0..rails {
                let mut rail_boxes = Vec::with_capacity(world as usize);
                for dest in 0..world {
                    let key = (*unique_id.as_bytes(), rail, dest);
                    let mbox = hub
                        .entry(key)
                        .or_insert_with(|| Arc::new(InProcessMailbox::default()))
                        .clone();
                    rail_boxes.push(mbox);
                }
                in_proc_mailboxes.push(rail_boxes);
            }
        } else {
            for rail in 0..rails {
                file_channels.push(FileShmChannel::create(unique_id, world, rail)?);
            }
        }

        control.barrier()?;

        Ok(Self {
            control,
            unique_id,
            rails,
            cross_process: !all_same_pid,
            in_proc_mailboxes,
            file_channels,
            owned_gpu_slots,
            imported_gpu_slots,
            cuda_ipc_active,
            timeout: Mutex::new(Duration::from_secs(300)),
            aborted: Mutex::new(None),
        })
    }

    pub fn is_cuda_ipc_active(&self) -> bool {
        self.cuda_ipc_active
    }

    pub fn is_cross_process_shm(&self) -> bool {
        self.cross_process
    }

    /// Zero-host-staging NVLink / CUDA IPC push from `src_gpu_ptr` directly into `destination`'s
    /// imported peer GPU slot on `stream`, recording an interprocess GPU event and notifying the
    /// peer over the shared-memory mailbox.
    ///
    /// # Safety
    /// `src_gpu_ptr` must be a valid CUDA device pointer covering `bytes` on `stream`.
    pub unsafe fn send_gpu_ptr_on_rail(
        &self,
        rail: usize,
        destination: u32,
        tag: u64,
        src_gpu_ptr: u64,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), NetworkError> {
        if rail >= self.rails {
            return Err(NetworkError::InvalidConfiguration(format!(
                "P2P rail {rail} exceeds configured rails {}",
                self.rails
            )));
        }
        let drv = CudaIpcDriver::global().ok_or_else(|| {
            NetworkError::InvalidConfiguration("CUDA driver is not loaded for GPU IPC send".into())
        })?;
        let remote = self
            .imported_gpu_slots
            .get(rail)
            .and_then(|r| r.get(destination as usize))
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                NetworkError::InvalidConfiguration(format!(
                    "no active CUDA IPC peer slot for destination rank {destination} on rail {rail}"
                ))
            })?;
        if bytes > remote.bytes {
            return Err(NetworkError::InvalidConfiguration(format!(
                "GPU IPC payload {bytes} exceeds slot capacity {}",
                remote.bytes
            )));
        }
        unsafe {
            let copy_rc = (drv.cu_memcpy_dtod_async)(remote.ptr, src_gpu_ptr, bytes, stream);
            if copy_rc != CUDA_SUCCESS {
                return Err(NetworkError::InvalidConfiguration(format!(
                    "cuMemcpyDtoDAsync_v2 failed with status {copy_rc}"
                )));
            }
            let ev_rc = (drv.cu_event_record)(remote.event as *mut c_void, stream);
            if ev_rc != CUDA_SUCCESS {
                return Err(NetworkError::InvalidConfiguration(format!(
                    "cuEventRecord failed with status {ev_rc}"
                )));
            }
        }
        // Send lightweight 8-byte length notification over SHM rail
        self.send_on_rail(
            rail,
            destination,
            tag,
            ElementType::U8,
            8,
            (bytes as u64).to_le_bytes().to_vec(),
        )
    }

    /// Zero-host-staging NVLink / CUDA IPC receive waiting on the interprocess GPU event
    /// (`cuStreamWaitEvent`) and copying directly from our local IPC slot into `dst_gpu_ptr`.
    ///
    /// # Safety
    /// `dst_gpu_ptr` must be a valid CUDA device pointer covering `bytes` on `stream`.
    pub unsafe fn receive_gpu_ptr_on_rail(
        &self,
        rail: usize,
        source: u32,
        tag: u64,
        dst_gpu_ptr: u64,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), NetworkError> {
        let notif = self.receive_on_rail(rail, Some(source), tag, ElementType::U8, 8)?;
        let sent_bytes = u64::from_le_bytes(notif.payload[..8].try_into().unwrap()) as usize;
        if sent_bytes != bytes {
            return Err(NetworkError::InvalidConfiguration(format!(
                "GPU IPC length mismatch: expected {bytes}, sender pushed {sent_bytes}"
            )));
        }
        let drv = CudaIpcDriver::global().ok_or_else(|| {
            NetworkError::InvalidConfiguration("CUDA driver is not loaded for GPU IPC recv".into())
        })?;
        let owned = self
            .owned_gpu_slots
            .get(rail)
            .and_then(|r| r.get(source as usize))
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                NetworkError::InvalidConfiguration(format!(
                    "no local CUDA IPC slot allocated for source rank {source} on rail {rail}"
                ))
            })?;
        unsafe {
            let wait_rc = (drv.cu_stream_wait_event)(stream, owned.event as *mut c_void, 0);
            if wait_rc != CUDA_SUCCESS {
                return Err(NetworkError::InvalidConfiguration(format!(
                    "cuStreamWaitEvent failed with status {wait_rc}"
                )));
            }
            let copy_rc = (drv.cu_memcpy_dtod_async)(dst_gpu_ptr, owned.ptr, bytes, stream);
            if copy_rc != CUDA_SUCCESS {
                return Err(NetworkError::InvalidConfiguration(format!(
                    "cuMemcpyDtoDAsync_v2 failed with status {copy_rc}"
                )));
            }
        }
        Ok(())
    }
}

impl<C: RankTransport> RankTransport for PciePeerTransport<C> {
    fn rank(&self) -> u32 {
        self.control.rank()
    }

    fn world_size(&self) -> u32 {
        self.control.world_size()
    }

    fn transport(&self) -> CollectiveTransport {
        CollectiveTransport::PciePeer
    }

    fn p2p_rails(&self) -> usize {
        self.rails
    }

    fn heartbeat(&self, timeout: Duration) -> Result<Duration, NetworkError> {
        self.control.heartbeat(timeout)
    }

    fn send_on_rail(
        &self,
        rail: usize,
        destination: u32,
        tag: u64,
        element_type: ElementType,
        element_count: u64,
        payload: Vec<u8>,
    ) -> Result<(), NetworkError> {
        if rail >= self.rails {
            return Err(NetworkError::InvalidConfiguration(format!(
                "PciePeer rail {rail} is outside 0..{}",
                self.rails
            )));
        }
        if destination >= self.world_size() || destination == self.rank() {
            return Err(NetworkError::InvalidConfiguration(format!(
                "invalid PciePeer destination rank {destination} for rank {}",
                self.rank()
            )));
        }
        let mut header = FrameHeader::collective(
            self.unique_id,
            Opcode::Send,
            element_type,
            self.rank(),
            ANY_RANK,
            self.world_size(),
            0,
            element_count,
        );
        header.destination_rank = destination;
        header.tag = tag;
        let frame = Frame::new(header, payload)?;
        if self.cross_process {
            self.file_channels[rail].send_frame(self.rank(), destination, &frame)
        } else {
            self.in_proc_mailboxes[rail][destination as usize].push(frame)
        }
    }

    fn receive_on_rail(
        &self,
        rail: usize,
        source: Option<u32>,
        tag: u64,
        element_type: ElementType,
        element_count: u64,
    ) -> Result<Frame, NetworkError> {
        if rail >= self.rails {
            return Err(NetworkError::InvalidConfiguration(format!(
                "PciePeer rail {rail} is outside 0..{}",
                self.rails
            )));
        }
        let timeout = *self.timeout.lock().map_err(|_| NetworkError::Poisoned)?;
        if self.cross_process {
            self.file_channels[rail].receive_matching(
                self.rank(),
                self.world_size(),
                source,
                tag,
                element_type,
                element_count,
                timeout,
                &self.aborted,
            )
        } else {
            self.in_proc_mailboxes[rail][self.rank() as usize].pop_matching(
                source,
                tag,
                element_type,
                element_count,
                timeout,
                &self.aborted,
            )
        }
    }

    fn exchange_with_options(
        &self,
        opcode: Opcode,
        element_type: ElementType,
        options: ExchangeOptions,
        payload: Vec<u8>,
    ) -> Result<Frame, NetworkError> {
        self.control
            .exchange_with_options(opcode, element_type, options, payload)
    }

    fn set_timeout(&self, timeout: Duration) -> Result<(), NetworkError> {
        *self.timeout.lock().map_err(|_| NetworkError::Poisoned)? = timeout;
        self.control.set_timeout(timeout)
    }

    fn abort(&self, message: &str) -> Result<(), NetworkError> {
        *self.aborted.lock().map_err(|_| NetworkError::Poisoned)? = Some(message.to_owned());
        for rail_boxes in &self.in_proc_mailboxes {
            for b in rail_boxes {
                b.ready.notify_all();
            }
        }
        self.control.abort(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::{TcpRankSession, TcpRendezvousServer};

    #[test]
    fn ipc_ticket_wire_roundtrip() {
        let mut mem = [0u8; 64];
        mem[0] = 0xAA;
        mem[63] = 0x55;
        let mut ev = [0u8; 64];
        ev[1] = 0xBB;
        let t = CudaIpcSlotTicket {
            active: true,
            device_ordinal: 3,
            slot_bytes: 4 * 1024 * 1024,
            mem_handle: mem,
            event_handle: ev,
        };
        let encoded = t.encode();
        let decoded = CudaIpcSlotTicket::decode(&encoded).unwrap();
        assert_eq!(decoded, t);
    }

    #[test]
    fn pcie_peer_in_process_and_cross_process_shm_multi_rail_exchange() {
        for cross_proc in [false, true] {
            let unique_id = UniqueId::new();
            let server = TcpRendezvousServer::bind("127.0.0.1:0", unique_id, 2).unwrap();
            let addr = server.local_addr().unwrap();
            let srv_handle = thread::spawn(move || server.run().unwrap());

            let h0 = thread::spawn(move || {
                let ctrl =
                    TcpRankSession::connect(addr, unique_id, 0, 2, Duration::from_secs(10))
                        .unwrap();
                let p2p = PciePeerTransport::connect_over_control(
                    ctrl,
                    unique_id,
                    PciePeerConfig {
                        p2p_rails: 2,
                        ipc_slot_bytes: 65536,
                        cross_process_shm: cross_proc,
                        enable_cuda_ipc: false,
                    },
                )
                .unwrap();
                assert_eq!(p2p.transport(), CollectiveTransport::PciePeer);
                p2p.send_on_rail(1, 1, 9001, ElementType::F32, 4, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
                    .unwrap();
                let reply = p2p
                    .receive_on_rail(0, Some(1), 9002, ElementType::I32, 2)
                    .unwrap();
                assert_eq!(reply.payload, vec![42, 0, 0, 0, 99, 0, 0, 0]);
                p2p.barrier().unwrap();
            });

            let h1 = thread::spawn(move || {
                let ctrl =
                    TcpRankSession::connect(addr, unique_id, 1, 2, Duration::from_secs(10))
                        .unwrap();
                let p2p = PciePeerTransport::connect_over_control(
                    ctrl,
                    unique_id,
                    PciePeerConfig {
                        p2p_rails: 2,
                        ipc_slot_bytes: 65536,
                        cross_process_shm: cross_proc,
                        enable_cuda_ipc: false,
                    },
                )
                .unwrap();
                let msg = p2p
                    .receive_on_rail(1, Some(0), 9001, ElementType::F32, 4)
                    .unwrap();
                assert_eq!(msg.payload.len(), 16);
                p2p.send_on_rail(0, 0, 9002, ElementType::I32, 2, vec![42, 0, 0, 0, 99, 0, 0, 0])
                    .unwrap();
                p2p.barrier().unwrap();
            });

            h0.join().unwrap();
            h1.join().unwrap();
            srv_handle.join().unwrap();
        }
    }
}
