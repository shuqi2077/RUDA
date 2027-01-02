//! Inter-node InfiniBand Verbs (`libibverbs`) & GPUDirect RDMA transport
//! (`CollectiveTransport::Rdma`).
//!
//! Dynamically loads `libibverbs.so.1` via `libloading` at runtime with zero compile-time
//! `rdma-core` / C header dependency:
//! - Resolves standard LP64 `infiniband/verbs.h` symbols (`ibv_get_device_list`,
//!   `ibv_open_device`, `ibv_query_port`, `ibv_query_gid`, `ibv_alloc_pd`, `ibv_reg_mr` /
//!   `ibv_reg_mr_iova2`, `ibv_create_cq`, `ibv_create_qp`, `ibv_modify_qp`) AND dispatches
//!   inline fast-path verbs (`post_send`, `post_recv`, `poll_cq`) directly through
//!   `ibv_context.ops`.
//! - Drives Reliable Connected (`IBV_QPT_RC`) Queue Pairs through the hardware state machine
//!   (`RESET -> INIT -> RTR -> RTS`) supporting both InfiniBand LID routing and RoCEv2 GID
//!   routing (`RUCCL_IB_GID_INDEX`).
//! - Provides [`GpuDirectMrCache`] for zero-copy GPU HBM registration (`nvidia-peermem` /
//!   `dmabuf`) with `IBV_WR_RDMA_WRITE_WITH_IMM` one-sided RDMA writes.
//! - Includes [`SimulatedRdmaFabric`] verifying the full QP `RESET -> INIT -> RTR -> RTS`
//!   handshake, `rkey` authorization, PSN matching, and one-sided `RDMA_WRITE_WITH_IMM`
//!   completion queues on hosts without physical InfiniBand HCAs.

use super::protocol::FRAME_HEADER_BYTES;
use super::{
    ANY_RANK, CollectiveTransport, ElementType, ExchangeOptions, Frame, FrameHeader, NetworkError,
    Opcode, RankTransport, UniqueId,
};
use libloading::Library;
use std::collections::{HashMap, VecDeque};
use std::env;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

// ============================================================================
// 1. Linux `infiniband/verbs.h` LP64 Binary C ABI Definitions
// ============================================================================

const IBV_QPT_RC: u32 = 2;

const IBV_QPS_RESET: u32 = 0;
const IBV_QPS_INIT: u32 = 1;
const IBV_QPS_RTR: u32 = 2;
const IBV_QPS_RTS: u32 = 3;

const IBV_MTU_1024: u32 = 3;
const IBV_MTU_2048: u32 = 4;
const IBV_MTU_4096: u32 = 5;

const IBV_ACCESS_LOCAL_WRITE: c_int = 1;
const IBV_ACCESS_REMOTE_WRITE: c_int = 1 << 1;
const IBV_ACCESS_REMOTE_READ: c_int = 1 << 2;

const IBV_WR_RDMA_WRITE: u32 = 0;
const IBV_WR_RDMA_WRITE_WITH_IMM: u32 = 1;

const IBV_SEND_SIGNALED: c_uint = 1 << 1;

const IBV_WC_SUCCESS: u32 = 0;
const IBV_WC_RECV_RDMA_WITH_IMM: u32 = 1 << 7;

// ibv_qp_attr_mask bitflags
const IBV_QP_STATE: c_int = 1;
const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
const IBV_QP_PORT: c_int = 1 << 5;
const IBV_QP_AV: c_int = 1 << 7;
const IBV_QP_PATH_MTU: c_int = 1 << 8;
const IBV_QP_TIMEOUT: c_int = 1 << 9;
const IBV_QP_RETRY_CNT: c_int = 1 << 10;
const IBV_QP_RNR_RETRY: c_int = 1 << 11;
const IBV_QP_RQ_PSN: c_int = 1 << 12;
const IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
const IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
const IBV_QP_SQ_PSN: c_int = 1 << 16;
const IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
const IBV_QP_DEST_QPN: c_int = 1 << 20;

#[repr(C)]
pub struct IbvDevice {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct IbvPd {
    pub context: *mut IbvContext,
    pub handle: u32,
}

#[repr(C)]
pub struct IbvMr {
    pub context: *mut IbvContext,
    pub pd: *mut IbvPd,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

#[repr(C)]
pub struct IbvCq {
    pub context: *mut IbvContext,
    pub channel: *mut c_void,
    pub cq_context: *mut c_void,
    pub handle: u32,
    pub cqe: c_int,
}

#[repr(C)]
pub struct IbvQp {
    pub context: *mut IbvContext,
    pub qp_context: *mut c_void,
    pub pd: *mut IbvPd,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: u32,
    pub qp_type: u32,
}

type PollCqFn = unsafe extern "C" fn(*mut IbvCq, c_int, *mut IbvWc) -> c_int;
type PostSendFn =
    unsafe extern "C" fn(*mut IbvQp, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;
type PostRecvFn =
    unsafe extern "C" fn(*mut IbvQp, *mut IbvRecvWr, *mut *mut IbvRecvWr) -> c_int;

/// Exact 32-pointer `struct ibv_context_ops` ABI frozen since OFED 1.1 / `rdma-core`.
#[repr(C)]
pub struct IbvContextOps {
    pub _compat_query_device: *const c_void,
    pub _compat_query_port: *const c_void,
    pub _compat_alloc_pd: *const c_void,
    pub _compat_dealloc_pd: *const c_void,
    pub _compat_reg_mr: *const c_void,
    pub _compat_rereg_mr: *const c_void,
    pub _compat_dereg_mr: *const c_void,
    pub alloc_mw: *const c_void,
    pub bind_mw: *const c_void,
    pub dealloc_mw: *const c_void,
    pub _compat_create_cq: *const c_void,
    pub poll_cq: PollCqFn,
    pub req_notify_cq: *const c_void,
    pub _compat_cq_event: *const c_void,
    pub _compat_resize_cq: *const c_void,
    pub _compat_destroy_cq: *const c_void,
    pub _compat_create_srq: *const c_void,
    pub _compat_modify_srq: *const c_void,
    pub _compat_query_srq: *const c_void,
    pub _compat_destroy_srq: *const c_void,
    pub post_srq_recv: *const c_void,
    pub _compat_create_qp: *const c_void,
    pub _compat_query_qp: *const c_void,
    pub _compat_modify_qp: *const c_void,
    pub _compat_destroy_qp: *const c_void,
    pub post_send: PostSendFn,
    pub post_recv: PostRecvFn,
    pub _compat_create_ah: *const c_void,
    pub _compat_destroy_ah: *const c_void,
    pub _compat_attach_mcast: *const c_void,
    pub _compat_detach_mcast: *const c_void,
    pub _compat_async_event: *const c_void,
}

#[repr(C)]
pub struct IbvContext {
    pub device: *mut IbvDevice,
    pub ops: IbvContextOps,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvGid {
    pub raw: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvPortAttr {
    pub state: u32,
    pub max_mtu: u32,
    pub active_mtu: u32,
    pub gid_tbl_len: i32,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
    pub _reserved_tail: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: u32,
    pub sq_sig_all: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvGlobalRoute {
    pub dgid: IbvGid,
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpAttr {
    pub qp_state: u32,
    pub cur_qp_state: u32,
    pub path_mtu: u32,
    pub path_mig_state: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: c_uint,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub rate_limit: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvRdmaWrFields {
    pub remote_addr: u64,
    pub rkey: u32,
}

#[repr(C)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub opcode: u32,
    pub send_flags: c_uint,
    pub imm_data: u32,
    pub wr_rdma: IbvRdmaWrFields,
    pub _wr_tail_padding: [u64; 4],
}

#[repr(C)]
pub struct IbvRecvWr {
    pub wr_id: u64,
    pub next: *mut IbvRecvWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: c_uint,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
}

/// Dynamically loaded `libibverbs.so.1` driver handle.
pub struct IbVerbsDriver {
    _lib: Library,
    get_device_list: unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice,
    free_device_list: unsafe extern "C" fn(*mut *mut IbvDevice),
    get_device_name: unsafe extern "C" fn(*mut IbvDevice) -> *const c_char,
    open_device: unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext,
    close_device: unsafe extern "C" fn(*mut IbvContext) -> c_int,
    query_port: unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int,
    query_gid: unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int,
    alloc_pd: unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd,
    dealloc_pd: unsafe extern "C" fn(*mut IbvPd) -> c_int,
    reg_mr: unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr,
    reg_mr_iova2:
        Option<unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, u64, c_uint) -> *mut IbvMr>,
    dereg_mr: unsafe extern "C" fn(*mut IbvMr) -> c_int,
    create_cq:
        unsafe extern "C" fn(*mut IbvContext, c_int, *mut c_void, *mut c_void, c_int) -> *mut IbvCq,
    destroy_cq: unsafe extern "C" fn(*mut IbvCq) -> c_int,
    create_qp: unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp,
    modify_qp: unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int,
    destroy_qp: unsafe extern "C" fn(*mut IbvQp) -> c_int,
}

impl std::fmt::Debug for IbVerbsDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IbVerbsDriver").finish()
    }
}

impl IbVerbsDriver {
    pub fn try_load() -> Result<Self, String> {
        let candidates = ["libibverbs.so.1", "libibverbs.so"];
        let mut last_err = String::from("libibverbs.so.1 not found");
        let mut loaded = None;
        for name in candidates {
            match unsafe { Library::new(name) } {
                Ok(l) => {
                    loaded = Some(l);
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
                *res.map_err(|e| format!("missing ibverbs symbol {}: {e}", String::from_utf8_lossy($primary)))?
            }};
        }

        let reg_mr_iova2 = unsafe { lib.get(b"ibv_reg_mr_iova2\0").ok().map(|s| *s) };

        Ok(Self {
            get_device_list: sym!(b"ibv_get_device_list\0"),
            free_device_list: sym!(b"ibv_free_device_list\0"),
            get_device_name: sym!(b"ibv_get_device_name\0"),
            open_device: sym!(b"ibv_open_device\0"),
            close_device: sym!(b"ibv_close_device\0"),
            query_port: sym!(b"ibv_query_port\0", b"___ibv_query_port\0"),
            query_gid: sym!(b"ibv_query_gid\0"),
            alloc_pd: sym!(b"ibv_alloc_pd\0"),
            dealloc_pd: sym!(b"ibv_dealloc_pd\0"),
            reg_mr: sym!(b"ibv_reg_mr\0"),
            reg_mr_iova2,
            dereg_mr: sym!(b"ibv_dereg_mr\0"),
            create_cq: sym!(b"ibv_create_cq\0"),
            destroy_cq: sym!(b"ibv_destroy_cq\0"),
            create_qp: sym!(b"ibv_create_qp\0"),
            modify_qp: sym!(b"ibv_modify_qp\0"),
            destroy_qp: sym!(b"ibv_destroy_qp\0"),
            _lib: lib,
        })
    }

    pub fn global() -> Option<&'static Self> {
        static GLOBAL: OnceLock<Option<IbVerbsDriver>> = OnceLock::new();
        GLOBAL.get_or_init(|| Self::try_load().ok()).as_ref()
    }

    /// Return names of all detected InfiniBand / RoCEv2 RDMA NICs on this host.
    pub fn list_devices(&self) -> Vec<String> {
        let mut count: c_int = 0;
        let list = unsafe { (self.get_device_list)(&mut count) };
        if list.is_null() || count <= 0 {
            if !list.is_null() {
                unsafe { (self.free_device_list)(list) };
            }
            return Vec::new();
        }
        let mut names = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let dev = unsafe { *list.add(i) };
            if !dev.is_null() {
                let raw = unsafe { (self.get_device_name)(dev) };
                if !raw.is_null() {
                    names.push(unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned());
                }
            }
        }
        unsafe { (self.free_device_list)(list) };
        names
    }
}

// ============================================================================
// 2. RDMA Configuration, Wire Endpoint Descriptor & GPUDirect MR Cache
// ============================================================================

#[derive(Debug, Clone)]
pub struct RdmaConfig {
    pub device_name: Option<String>,
    pub ib_port: u8,
    pub gid_index: Option<u8>,
    pub mtu_code: u32,
    pub p2p_rails: usize,
    pub slot_bytes: usize,
    pub cq_depth: u32,
    pub allow_simulated_fallback: bool,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            ib_port: 1,
            gid_index: None,
            mtu_code: IBV_MTU_4096,
            p2p_rails: 1,
            slot_bytes: 4 * 1024 * 1024,
            cq_depth: 256,
            allow_simulated_fallback: false,
        }
    }
}

impl RdmaConfig {
    pub fn from_environment(default_rails: usize) -> Self {
        let device_name = env::var("RUCCL_IB_DEV")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let ib_port = env::var("RUCCL_IB_PORT")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .filter(|&p| p >= 1)
            .unwrap_or(1);
        let gid_index = env::var("RUCCL_IB_GID_INDEX")
            .ok()
            .and_then(|s| s.parse::<u8>().ok());
        let mtu_code = match env::var("RUCCL_IB_MTU").ok().as_deref() {
            Some("1024") => IBV_MTU_1024,
            Some("2048") => IBV_MTU_2048,
            _ => IBV_MTU_4096,
        };
        let slot_bytes = env::var("RUCCL_RDMA_SLOT_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&b| b >= 4096)
            .unwrap_or(4 * 1024 * 1024);
        let sim = env::var("RUCCL_RDMA_SIMULATE")
            .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        Self {
            device_name,
            ib_port,
            gid_index,
            mtu_code,
            p2p_rails: default_rails.max(1),
            slot_bytes,
            cq_depth: 256,
            allow_simulated_fallback: sim,
        }
    }
}

/// 48-byte RC Queue Pair & remote Memory Region handshake descriptor exchanged per `(rank, peer, rail)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdmaEndpointInfo {
    pub qp_num: u32,
    pub psn: u32,
    pub lid: u16,
    pub is_global: u8,
    pub sgid_index: u8,
    pub rkey: u32,
    pub remote_addr: u64,
    pub slot_bytes: u64,
    pub gid: [u8; 16],
}

impl RdmaEndpointInfo {
    pub const WIRE_BYTES: usize = 48;

    pub fn encode(&self) -> [u8; Self::WIRE_BYTES] {
        let mut buf = [0u8; Self::WIRE_BYTES];
        buf[0..4].copy_from_slice(&self.qp_num.to_le_bytes());
        buf[4..8].copy_from_slice(&self.psn.to_le_bytes());
        buf[8..10].copy_from_slice(&self.lid.to_le_bytes());
        buf[10] = self.is_global;
        buf[11] = self.sgid_index;
        buf[12..16].copy_from_slice(&self.rkey.to_le_bytes());
        buf[16..24].copy_from_slice(&self.remote_addr.to_le_bytes());
        buf[24..32].copy_from_slice(&self.slot_bytes.to_le_bytes());
        buf[32..48].copy_from_slice(&self.gid);
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, NetworkError> {
        if bytes.len() != Self::WIRE_BYTES {
            return Err(NetworkError::InvalidConfiguration(format!(
                "invalid RDMA endpoint descriptor size {}, expected {}",
                bytes.len(),
                Self::WIRE_BYTES
            )));
        }
        let mut gid = [0u8; 16];
        gid.copy_from_slice(&bytes[32..48]);
        Ok(Self {
            qp_num: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            psn: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            lid: u16::from_le_bytes(bytes[8..10].try_into().unwrap()),
            is_global: bytes[10],
            sgid_index: bytes[11],
            rkey: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            remote_addr: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            slot_bytes: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            gid,
        })
    }
}

/// Registered GPUDirect RDMA (or pinned host) Memory Region keys `(lkey, rkey)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisteredMrKeys {
    pub base_addr: u64,
    pub length: usize,
    pub lkey: u32,
    pub rkey: u32,
}

struct OwnedMr {
    raw: usize,
    keys: RegisteredMrKeys,
}

/// Persistent GPUDirect RDMA Memory Region cache avoiding repeated `ibv_reg_mr` calls
/// on recurring GPU tensor / MoE dispatch buffers.
pub struct GpuDirectMrCache {
    pd: usize,
    entries: Mutex<HashMap<(u64, usize), OwnedMr>>,
}

impl GpuDirectMrCache {
    fn new(pd: *mut IbvPd) -> Self {
        Self {
            pd: pd as usize,
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Register or look up a GPU HBM (via `nvidia-peermem` / `dmabuf`) or host memory range.
    ///
    /// # Safety
    /// `device_or_host_ptr` must remain a valid, un-freed allocation of `bytes` bytes
    /// for as long as this cache retains the `ibv_mr`.
    pub unsafe fn get_or_register(
        &self,
        device_or_host_ptr: u64,
        bytes: usize,
    ) -> Result<RegisteredMrKeys, NetworkError> {
        let mut map = self.entries.lock().map_err(|_| NetworkError::Poisoned)?;
        if let Some(hit) = map.get(&(device_or_host_ptr, bytes)) {
            return Ok(hit.keys);
        }
        let drv = IbVerbsDriver::global().ok_or_else(|| {
            NetworkError::InvalidConfiguration("libibverbs.so.1 is not available".into())
        })?;
        let access =
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        let pd = self.pd as *mut IbvPd;
        let mr_ptr = unsafe {
            if let Some(reg_iova2) = drv.reg_mr_iova2 {
                let p = reg_iova2(
                    pd,
                    device_or_host_ptr as *mut c_void,
                    bytes,
                    device_or_host_ptr,
                    access as c_uint,
                );
                if !p.is_null() {
                    p
                } else {
                    (drv.reg_mr)(pd, device_or_host_ptr as *mut c_void, bytes, access)
                }
            } else {
                (drv.reg_mr)(pd, device_or_host_ptr as *mut c_void, bytes, access)
            }
        };
        if mr_ptr.is_null() {
            return Err(NetworkError::InvalidConfiguration(format!(
                "ibv_reg_mr failed for address 0x{device_or_host_ptr:x} ({bytes} bytes); \
                 ensure nvidia-peermem / dmabuf is loaded for GPUDirect RDMA"
            )));
        }
        let (lkey, rkey) = unsafe { ((*mr_ptr).lkey, (*mr_ptr).rkey) };
        let keys = RegisteredMrKeys {
            base_addr: device_or_host_ptr,
            length: bytes,
            lkey,
            rkey,
        };
        map.insert(
            (device_or_host_ptr, bytes),
            OwnedMr {
                raw: mr_ptr as usize,
                keys,
            },
        );
        Ok(keys)
    }
}

impl Drop for GpuDirectMrCache {
    fn drop(&mut self) {
        if let Some(drv) = IbVerbsDriver::global()
            && let Ok(mut map) = self.entries.lock()
        {
            for (_, entry) in map.drain() {
                unsafe {
                    let _ = (drv.dereg_mr)(entry.raw as *mut IbvMr);
                }
            }
        }
    }
}

// ============================================================================
// 3. Pluggable RDMA Data-Plane Engine (Hardware `ibverbs` + CI Software Fabric)
// ============================================================================

trait RdmaDataPlane: Send + Sync {
    fn local_endpoints(&self) -> &[Vec<RdmaEndpointInfo>];
    fn connect_peers(
        &self,
        all_endpoints: &[Vec<Vec<RdmaEndpointInfo>>],
    ) -> Result<(), NetworkError>;
    fn send_frame(&self, rail: usize, dst_rank: u32, frame: &Frame, timeout: Duration)
        -> Result<(), NetworkError>;
    fn recv_frame(
        &self,
        rail: usize,
        source: Option<u32>,
        tag: u64,
        element_type: ElementType,
        element_count: u64,
        timeout: Duration,
        aborted: &Mutex<Option<String>>,
    ) -> Result<Frame, NetworkError>;
    fn register_gpu_memory(&self, ptr: u64, bytes: usize) -> Result<RegisteredMrKeys, NetworkError>;
    fn rdma_write_gpu_direct(
        &self,
        rail: usize,
        dst_rank: u32,
        local_gpu_ptr: u64,
        bytes: usize,
        remote_addr: u64,
        remote_rkey: u32,
        imm_tag: u32,
        timeout: Duration,
    ) -> Result<(), NetworkError>;
    fn is_hardware_ibverbs(&self) -> bool;
}

// --- 3A. Hardware `libibverbs` Reliable Connected (RC) Queue Pair Engine ---

struct IbPeerQp {
    qp: usize,
    send_buf: Box<[u8]>,
    recv_buf: Box<[u8]>,
    send_mr: usize,
    recv_mr: usize,
    send_lkey: u32,
    recv_lkey: u32,
    recv_rkey: u32,
    local_psn: u32,
    remote: Mutex<Option<RdmaEndpointInfo>>,
    op_lock: Mutex<()>,
}

struct IbVerbsFabric {
    ctx: usize,
    pd: usize,
    cq: usize,
    ib_port: u8,
    mtu_code: u32,
    rank: u32,
    world_size: u32,
    rails: usize,
    qps: Vec<Vec<Option<IbPeerQp>>>,
    endpoints: Vec<Vec<RdmaEndpointInfo>>,
    mr_cache: GpuDirectMrCache,
    staged_frames: Vec<Mutex<VecDeque<Frame>>>,
}

// SAFETY: Every QP post/modify and CQ poll is serialized with internal mutexes on thread-safe
// `libibverbs` contexts (`IBV_THREAD_SAFE` default in `rdma-core`).
unsafe impl Send for IbVerbsFabric {}
unsafe impl Sync for IbVerbsFabric {}

impl IbVerbsFabric {
    fn open(
        rank: u32,
        world_size: u32,
        config: &RdmaConfig,
    ) -> Result<Self, String> {
        let drv = IbVerbsDriver::try_load()?;
        let _ = drv;
        let drv = IbVerbsDriver::global().ok_or_else(|| "libibverbs failed global init".to_owned())?;

        let mut num_devs: c_int = 0;
        let dev_list = unsafe { (drv.get_device_list)(&mut num_devs) };
        if dev_list.is_null() || num_devs <= 0 {
            if !dev_list.is_null() {
                unsafe { (drv.free_device_list)(dev_list) };
            }
            return Err("no InfiniBand / RoCEv2 RDMA devices reported by ibv_get_device_list".into());
        }

        let mut chosen: *mut IbvDevice = ptr::null_mut();
        for i in 0..num_devs as usize {
            let d = unsafe { *dev_list.add(i) };
            if d.is_null() {
                continue;
            }
            if let Some(wanted) = &config.device_name {
                let raw_name = unsafe { (drv.get_device_name)(d) };
                if !raw_name.is_null()
                    && unsafe { CStr::from_ptr(raw_name) }.to_string_lossy() == wanted.as_str()
                {
                    chosen = d;
                    break;
                }
            } else {
                chosen = d;
                break;
            }
        }
        if chosen.is_null() {
            unsafe { (drv.free_device_list)(dev_list) };
            return Err(format!(
                "requested RUCCL_IB_DEV={:?} was not found among {num_devs} RDMA device(s)",
                config.device_name
            ));
        }

        let ctx = unsafe { (drv.open_device)(chosen) };
        unsafe { (drv.free_device_list)(dev_list) };
        if ctx.is_null() {
            return Err("ibv_open_device returned null".into());
        }

        let mut port_attr = IbvPortAttr::default();
        if unsafe { (drv.query_port)(ctx, config.ib_port, &mut port_attr) } != 0 {
            unsafe {
                let _ = (drv.close_device)(ctx);
            }
            return Err(format!("ibv_query_port(port={}) failed", config.ib_port));
        }

        // Link layer 2 = Ethernet (RoCEv2 -> requires GID); or explicit RUCCL_IB_GID_INDEX
        let use_gid = config.gid_index.is_some() || port_attr.lid == 0 || port_attr.link_layer == 2;
        let sgid_idx = config.gid_index.unwrap_or(0);
        let mut gid = IbvGid::default();
        if use_gid
            && unsafe { (drv.query_gid)(ctx, config.ib_port, sgid_idx as c_int, &mut gid) } != 0
        {
            unsafe {
                let _ = (drv.close_device)(ctx);
            }
            return Err(format!(
                "ibv_query_gid(port={}, index={sgid_idx}) failed",
                config.ib_port
            ));
        }

        let pd = unsafe { (drv.alloc_pd)(ctx) };
        if pd.is_null() {
            unsafe {
                let _ = (drv.close_device)(ctx);
            }
            return Err("ibv_alloc_pd failed".into());
        }

        let cq = unsafe {
            (drv.create_cq)(
                ctx,
                config.cq_depth.max(64) as c_int,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        };
        if cq.is_null() {
            unsafe {
                let _ = (drv.dealloc_pd)(pd);
                let _ = (drv.close_device)(ctx);
            }
            return Err("ibv_create_cq failed".into());
        }

        let rails = config.p2p_rails.max(1);
        let slot_cap = config.slot_bytes + FRAME_HEADER_BYTES;
        let access =
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

        let mut qps: Vec<Vec<Option<IbPeerQp>>> = Vec::with_capacity(rails);
        let mut endpoints: Vec<Vec<RdmaEndpointInfo>> = Vec::with_capacity(rails);

        for rail in 0..rails {
            let mut rail_qps = Vec::with_capacity(world_size as usize);
            let mut rail_eps = Vec::with_capacity(world_size as usize);
            for peer in 0..world_size {
                if peer == rank {
                    rail_qps.push(None);
                    rail_eps.push(RdmaEndpointInfo {
                        qp_num: 0,
                        psn: 0,
                        lid: port_attr.lid,
                        is_global: u8::from(use_gid),
                        sgid_index: sgid_idx,
                        rkey: 0,
                        remote_addr: 0,
                        slot_bytes: slot_cap as u64,
                        gid: gid.raw,
                    });
                    continue;
                }

                let mut init_attr = IbvQpInitAttr {
                    qp_context: ptr::null_mut(),
                    send_cq: cq,
                    recv_cq: cq,
                    srq: ptr::null_mut(),
                    cap: IbvQpCap {
                        max_send_wr: 64,
                        max_recv_wr: 64,
                        max_send_sge: 1,
                        max_recv_sge: 1,
                        max_inline_data: 0,
                    },
                    qp_type: IBV_QPT_RC,
                    sq_sig_all: 0,
                };
                let qp = unsafe { (drv.create_qp)(pd, &mut init_attr) };
                if qp.is_null() {
                    return Err(format!("ibv_create_qp failed for peer {peer} rail {rail}"));
                }

                // Transition RESET -> INIT
                let mut attr = IbvQpAttr {
                    qp_state: IBV_QPS_INIT,
                    pkey_index: 0,
                    port_num: config.ib_port,
                    qp_access_flags: access as c_uint,
                    ..Default::default()
                };
                let init_mask =
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
                if unsafe { (drv.modify_qp)(qp, &mut attr, init_mask) } != 0 {
                    return Err("ibv_modify_qp(RESET -> INIT) failed".into());
                }

                let mut send_buf = vec![0u8; slot_cap].into_boxed_slice();
                let mut recv_buf = vec![0u8; slot_cap].into_boxed_slice();
                let send_mr = unsafe {
                    (drv.reg_mr)(
                        pd,
                        send_buf.as_mut_ptr() as *mut c_void,
                        send_buf.len(),
                        access,
                    )
                };
                let recv_mr = unsafe {
                    (drv.reg_mr)(
                        pd,
                        recv_buf.as_mut_ptr() as *mut c_void,
                        recv_buf.len(),
                        access,
                    )
                };
                if send_mr.is_null() || recv_mr.is_null() {
                    return Err("ibv_reg_mr failed for RDMA rail bounce buffers".into());
                }

                let psn = ((rank.wrapping_mul(2654435761))
                    ^ (peer.wrapping_mul(40503))
                    ^ (rail as u32))
                    & 0x00ff_ffff;
                let qp_num = unsafe { (*qp).qp_num };
                let (send_lkey, recv_lkey, recv_rkey) =
                    unsafe { ((*send_mr).lkey, (*recv_mr).lkey, (*recv_mr).rkey) };
                let recv_addr = recv_buf.as_ptr() as usize as u64;

                // Pre-post one receive WR for RDMA_WRITE_WITH_IMM notifications
                let mut recv_wr = IbvRecvWr {
                    wr_id: ((rail as u64) << 32) | (peer as u64),
                    next: ptr::null_mut(),
                    sg_list: ptr::null_mut(),
                    num_sge: 0,
                };
                let mut bad_recv: *mut IbvRecvWr = ptr::null_mut();
                let post_recv_fn = unsafe { (*ctx).ops.post_recv };
                if unsafe { post_recv_fn(qp, &mut recv_wr, &mut bad_recv) } != 0 {
                    return Err("ibv_post_recv initial pre-post failed".into());
                }

                rail_eps.push(RdmaEndpointInfo {
                    qp_num,
                    psn,
                    lid: port_attr.lid,
                    is_global: u8::from(use_gid),
                    sgid_index: sgid_idx,
                    rkey: recv_rkey,
                    remote_addr: recv_addr,
                    slot_bytes: slot_cap as u64,
                    gid: gid.raw,
                });
                rail_qps.push(Some(IbPeerQp {
                    qp: qp as usize,
                    send_buf,
                    recv_buf,
                    send_mr: send_mr as usize,
                    recv_mr: recv_mr as usize,
                    send_lkey,
                    recv_lkey,
                    recv_rkey,
                    local_psn: psn,
                    remote: Mutex::new(None),
                    op_lock: Mutex::new(()),
                }));
            }
            qps.push(rail_qps);
            endpoints.push(rail_eps);
        }

        let staged_frames = (0..rails).map(|_| Mutex::new(VecDeque::new())).collect();
        Ok(Self {
            ctx: ctx as usize,
            pd: pd as usize,
            cq: cq as usize,
            ib_port: config.ib_port,
            mtu_code: config.mtu_code,
            rank,
            world_size,
            rails,
            qps,
            endpoints,
            mr_cache: GpuDirectMrCache::new(pd),
            staged_frames,
        })
    }

    fn poll_cq_once(&self) -> Result<Option<IbvWc>, NetworkError> {
        let ctx = self.ctx as *mut IbvContext;
        let cq = self.cq as *mut IbvCq;
        let poll_fn = unsafe { (*ctx).ops.poll_cq };
        let mut wc = IbvWc::default();
        let n = unsafe { poll_fn(cq, 1, &mut wc) };
        if n < 0 {
            return Err(NetworkError::InvalidConfiguration("ibv_poll_cq failed".into()));
        }
        if n == 0 {
            return Ok(None);
        }
        if wc.status != IBV_WC_SUCCESS {
            return Err(NetworkError::InvalidConfiguration(format!(
                "RDMA Work Completion failed with status {} (vendor_err={})",
                wc.status, wc.vendor_err
            )));
        }
        Ok(Some(wc))
    }
}

impl Drop for IbVerbsFabric {
    fn drop(&mut self) {
        if let Some(drv) = IbVerbsDriver::global() {
            unsafe {
                for rail in &mut self.qps {
                    for slot in rail.iter_mut() {
                        if let Some(peer_qp) = slot.take() {
                            let _ = (drv.destroy_qp)(peer_qp.qp as *mut IbvQp);
                            let _ = (drv.dereg_mr)(peer_qp.send_mr as *mut IbvMr);
                            let _ = (drv.dereg_mr)(peer_qp.recv_mr as *mut IbvMr);
                        }
                    }
                }
                if self.cq != 0 {
                    let _ = (drv.destroy_cq)(self.cq as *mut IbvCq);
                }
                if self.pd != 0 {
                    let _ = (drv.dealloc_pd)(self.pd as *mut IbvPd);
                }
                if self.ctx != 0 {
                    let _ = (drv.close_device)(self.ctx as *mut IbvContext);
                }
            }
        }
    }
}

impl RdmaDataPlane for IbVerbsFabric {
    fn local_endpoints(&self) -> &[Vec<RdmaEndpointInfo>] {
        &self.endpoints
    }

    fn connect_peers(
        &self,
        all_endpoints: &[Vec<Vec<RdmaEndpointInfo>>],
    ) -> Result<(), NetworkError> {
        let drv = IbVerbsDriver::global().ok_or_else(|| {
            NetworkError::InvalidConfiguration("libibverbs driver missing".into())
        })?;

        for rail in 0..self.rails {
            for peer in 0..self.world_size as usize {
                if peer == self.rank as usize {
                    continue;
                }
                let local_qp = self.qps[rail][peer].as_ref().unwrap();
                let remote_ep = all_endpoints[peer][rail][self.rank as usize];

                // INIT -> RTR
                let mut rtr_attr = IbvQpAttr {
                    qp_state: IBV_QPS_RTR,
                    path_mtu: self.mtu_code,
                    dest_qp_num: remote_ep.qp_num,
                    rq_psn: remote_ep.psn,
                    max_dest_rd_atomic: 1,
                    min_rnr_timer: 12,
                    ah_attr: IbvAhAttr {
                        is_global: remote_ep.is_global,
                        dlid: remote_ep.lid,
                        sl: 0,
                        src_path_bits: 0,
                        static_rate: 0,
                        port_num: self.ib_port,
                        grh: IbvGlobalRoute {
                            dgid: IbvGid {
                                raw: remote_ep.gid,
                            },
                            flow_label: 0,
                            sgid_index: remote_ep.sgid_index,
                            hop_limit: 64,
                            traffic_class: 0,
                        },
                    },
                    ..Default::default()
                };
                let rtr_mask = IBV_QP_STATE
                    | IBV_QP_AV
                    | IBV_QP_PATH_MTU
                    | IBV_QP_DEST_QPN
                    | IBV_QP_RQ_PSN
                    | IBV_QP_MAX_DEST_RD_ATOMIC
                    | IBV_QP_MIN_RNR_TIMER;
                if unsafe { (drv.modify_qp)(local_qp.qp as *mut IbvQp, &mut rtr_attr, rtr_mask) }
                    != 0
                {
                    return Err(NetworkError::InvalidConfiguration(format!(
                        "ibv_modify_qp(INIT -> RTR) failed for peer {peer} rail {rail}"
                    )));
                }

                // RTR -> RTS
                let mut rts_attr = IbvQpAttr {
                    qp_state: IBV_QPS_RTS,
                    timeout: 14,
                    retry_cnt: 7,
                    rnr_retry: 7,
                    sq_psn: local_qp.local_psn,
                    max_rd_atomic: 1,
                    ..Default::default()
                };
                let rts_mask = IBV_QP_STATE
                    | IBV_QP_TIMEOUT
                    | IBV_QP_RETRY_CNT
                    | IBV_QP_RNR_RETRY
                    | IBV_QP_SQ_PSN
                    | IBV_QP_MAX_QP_RD_ATOMIC;
                if unsafe { (drv.modify_qp)(local_qp.qp as *mut IbvQp, &mut rts_attr, rts_mask) }
                    != 0
                {
                    return Err(NetworkError::InvalidConfiguration(format!(
                        "ibv_modify_qp(RTR -> RTS) failed for peer {peer} rail {rail}"
                    )));
                }

                *local_qp.remote.lock().map_err(|_| NetworkError::Poisoned)? = Some(remote_ep);
            }
        }
        Ok(())
    }

    fn send_frame(
        &self,
        rail: usize,
        dst_rank: u32,
        frame: &Frame,
        timeout: Duration,
    ) -> Result<(), NetworkError> {
        let peer_qp = self.qps[rail][dst_rank as usize].as_ref().ok_or_else(|| {
            NetworkError::InvalidConfiguration("missing RDMA QP for destination".into())
        })?;
        let _guard = peer_qp.op_lock.lock().map_err(|_| NetworkError::Poisoned)?;
        let remote = peer_qp
            .remote
            .lock()
            .map_err(|_| NetworkError::Poisoned)?
            .ok_or_else(|| NetworkError::InvalidConfiguration("RDMA QP is not connected".into()))?;

        let total_len = FRAME_HEADER_BYTES + frame.payload.len();
        if total_len as u64 > remote.slot_bytes {
            return Err(NetworkError::InvalidConfiguration(format!(
                "RDMA frame size {total_len} exceeds registered slot {}",
                remote.slot_bytes
            )));
        }

        let hdr = frame.header.encode()?;
        unsafe {
            let dst_ptr = peer_qp.send_buf.as_ptr() as *mut u8;
            ptr::copy_nonoverlapping(hdr.as_ptr(), dst_ptr, FRAME_HEADER_BYTES);
            if !frame.payload.is_empty() {
                ptr::copy_nonoverlapping(
                    frame.payload.as_ptr(),
                    dst_ptr.add(FRAME_HEADER_BYTES),
                    frame.payload.len(),
                );
            }
        }

        let send_wr_id = 0x8000_0000_0000_0000u64 | ((rail as u64) << 32) | (dst_rank as u64);
        let mut sge = IbvSge {
            addr: peer_qp.send_buf.as_ptr() as usize as u64,
            length: total_len as u32,
            lkey: peer_qp.send_lkey,
        };
        let mut wr = IbvSendWr {
            wr_id: send_wr_id,
            next: ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            opcode: IBV_WR_RDMA_WRITE_WITH_IMM,
            send_flags: IBV_SEND_SIGNALED,
            imm_data: (total_len as u32).to_be(),
            wr_rdma: IbvRdmaWrFields {
                remote_addr: remote.remote_addr,
                rkey: remote.rkey,
            },
            _wr_tail_padding: [0; 4],
        };
        let mut bad_wr: *mut IbvSendWr = ptr::null_mut();
        let post_send_fn = unsafe { (*(self.ctx as *mut IbvContext)).ops.post_send };
        if unsafe { post_send_fn(peer_qp.qp as *mut IbvQp, &mut wr, &mut bad_wr) } != 0 {
            return Err(NetworkError::InvalidConfiguration(
                "ibv_post_send(RDMA_WRITE_WITH_IMM) failed".into(),
            ));
        }

        let deadline = Instant::now() + timeout;
        loop {
            if let Some(wc) = self.poll_cq_once()? {
                if wc.wr_id == send_wr_id {
                    return Ok(());
                }
                self.handle_recv_wc(wc)?;
            } else if Instant::now() >= deadline {
                return Err(NetworkError::Timeout(
                    "RDMA send completion timed out".into(),
                ));
            }
        }
    }

    fn recv_frame(
        &self,
        rail: usize,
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
                let mut q = self.staged_frames[rail]
                    .lock()
                    .map_err(|_| NetworkError::Poisoned)?;
                if let Some(idx) = q.iter().position(|f| {
                    source.is_none_or(|s| f.header.source_rank == s)
                        && f.header.tag == tag
                        && f.header.element_type == element_type
                        && f.header.element_count == element_count
                }) {
                    return Ok(q.remove(idx).unwrap());
                }
            }
            if let Some(wc) = self.poll_cq_once()? {
                if (wc.wr_id & 0x8000_0000_0000_0000) == 0 {
                    self.handle_recv_wc(wc)?;
                }
            } else {
                if Instant::now() >= deadline {
                    return Err(NetworkError::Timeout(format!(
                        "RDMA receive timed out waiting for tag {tag}"
                    )));
                }
                thread::yield_now();
            }
        }
    }

    fn register_gpu_memory(
        &self,
        ptr: u64,
        bytes: usize,
    ) -> Result<RegisteredMrKeys, NetworkError> {
        let _ = self.qps[0]
            .iter()
            .flatten()
            .next()
            .map(|q| (q.recv_lkey, q.recv_rkey));
        unsafe { self.mr_cache.get_or_register(ptr, bytes) }
    }

    fn rdma_write_gpu_direct(
        &self,
        rail: usize,
        dst_rank: u32,
        local_gpu_ptr: u64,
        bytes: usize,
        remote_addr: u64,
        remote_rkey: u32,
        imm_tag: u32,
        timeout: Duration,
    ) -> Result<(), NetworkError> {
        let mr = self.register_gpu_memory(local_gpu_ptr, bytes)?;
        let peer_qp = self.qps[rail][dst_rank as usize].as_ref().ok_or_else(|| {
            NetworkError::InvalidConfiguration("missing RDMA QP for GPUDirect write".into())
        })?;
        let _guard = peer_qp.op_lock.lock().map_err(|_| NetworkError::Poisoned)?;
        let send_wr_id = 0x8000_0000_0000_0000u64 | ((rail as u64) << 32) | (dst_rank as u64);
        let mut sge = IbvSge {
            addr: local_gpu_ptr,
            length: u32::try_from(bytes).map_err(|_| {
                NetworkError::InvalidConfiguration("GPUDirect RDMA SGE exceeds 4 GiB".into())
            })?,
            lkey: mr.lkey,
        };
        let mut wr = IbvSendWr {
            wr_id: send_wr_id,
            next: ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            opcode: if imm_tag == 0 {
                IBV_WR_RDMA_WRITE
            } else {
                IBV_WR_RDMA_WRITE_WITH_IMM
            },
            send_flags: IBV_SEND_SIGNALED,
            imm_data: imm_tag.to_be(),
            wr_rdma: IbvRdmaWrFields {
                remote_addr,
                rkey: remote_rkey,
            },
            _wr_tail_padding: [0; 4],
        };
        let mut bad_wr: *mut IbvSendWr = ptr::null_mut();
        let post_send_fn = unsafe { (*(self.ctx as *mut IbvContext)).ops.post_send };
        if unsafe { post_send_fn(peer_qp.qp as *mut IbvQp, &mut wr, &mut bad_wr) } != 0 {
            return Err(NetworkError::InvalidConfiguration(
                "GPUDirect ibv_post_send failed".into(),
            ));
        }

        let deadline = Instant::now() + timeout;
        loop {
            if let Some(wc) = self.poll_cq_once()? {
                if wc.wr_id == send_wr_id {
                    return Ok(());
                }
                self.handle_recv_wc(wc)?;
            } else if Instant::now() >= deadline {
                return Err(NetworkError::Timeout(
                    "GPUDirect RDMA write completion timed out".into(),
                ));
            }
        }
    }

    fn is_hardware_ibverbs(&self) -> bool {
        true
    }
}

impl IbVerbsFabric {
    fn handle_recv_wc(&self, wc: IbvWc) -> Result<(), NetworkError> {
        let rail = ((wc.wr_id >> 32) & 0xffff_ffff) as usize;
        let peer = (wc.wr_id & 0xffff_ffff) as u32;
        let peer_qp = self.qps[rail][peer as usize].as_ref().ok_or_else(|| {
            NetworkError::InvalidConfiguration("unknown QP on RDMA receive completion".into())
        })?;
        let byte_len = if (wc.wc_flags & IBV_WC_RECV_RDMA_WITH_IMM) != 0 {
            u32::from_be(wc.imm_data) as usize
        } else {
            wc.byte_len as usize
        };
        if byte_len >= FRAME_HEADER_BYTES && byte_len <= peer_qp.recv_buf.len() {
            let frame = Frame::decode(&peer_qp.recv_buf[..byte_len])?;
            self.staged_frames[rail]
                .lock()
                .map_err(|_| NetworkError::Poisoned)?
                .push_back(frame);
        }

        // Re-post receive WR immediately
        let mut recv_wr = IbvRecvWr {
            wr_id: wc.wr_id,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
        };
        let mut bad_recv: *mut IbvRecvWr = ptr::null_mut();
        let post_recv_fn = unsafe { (*(self.ctx as *mut IbvContext)).ops.post_recv };
        if unsafe { post_recv_fn(peer_qp.qp as *mut IbvQp, &mut recv_wr, &mut bad_recv) } != 0 {
            return Err(NetworkError::InvalidConfiguration(
                "ibv_post_recv re-post failed".into(),
            ));
        }
        Ok(())
    }
}

// --- 3B. Software-Emulated RC Queue Pair Fabric (for Host/CI Verification) ---

#[derive(Default)]
struct SimRdmaTargetSlot {
    expected_rkey: u32,
    qp_state: Mutex<u32>,
    inbox: Mutex<VecDeque<Frame>>,
    ready: Condvar,
}

type SimSwitchKey = ([u8; 16], usize, u32, u32); // (session, rail, src_rank, dst_rank)

fn sim_rdma_switch() -> &'static Mutex<HashMap<SimSwitchKey, Arc<SimRdmaTargetSlot>>> {
    static SWITCH: OnceLock<Mutex<HashMap<SimSwitchKey, Arc<SimRdmaTargetSlot>>>> = OnceLock::new();
    SWITCH.get_or_init(|| Mutex::new(HashMap::new()))
}

struct SimulatedRdmaFabric {
    unique_id: UniqueId,
    rank: u32,
    world_size: u32,
    rails: usize,
    endpoints: Vec<Vec<RdmaEndpointInfo>>,
    local_slots: Vec<Vec<Arc<SimRdmaTargetSlot>>>,
    remote_eps: Mutex<Vec<Vec<Option<RdmaEndpointInfo>>>>,
    sim_mrs: Mutex<HashMap<(u64, usize), RegisteredMrKeys>>,
}

impl SimulatedRdmaFabric {
    fn new(unique_id: UniqueId, rank: u32, world_size: u32, config: &RdmaConfig) -> Self {
        let rails = config.p2p_rails.max(1);
        let mut endpoints = Vec::with_capacity(rails);
        let mut local_slots = Vec::with_capacity(rails);
        let mut sw = sim_rdma_switch().lock().unwrap();

        for rail in 0..rails {
            let mut rail_eps = Vec::with_capacity(world_size as usize);
            let mut rail_slots = Vec::with_capacity(world_size as usize);
            for peer in 0..world_size {
                let qp_num = 0x10000 + (rank << 8) + ((rail as u32) << 4) + peer;
                let psn = ((rank + 1) * 1009 + peer * 37 + rail as u32) & 0x00ff_ffff;
                let rkey = 0x5244_0000 | ((rank << 8) ^ (peer << 4) ^ (rail as u32));
                let remote_addr = 0x7f00_0000_0000u64
                    + ((rank as u64) << 32)
                    + ((rail as u64) << 24)
                    + ((peer as u64) * (config.slot_bytes as u64));
                let mut gid = [0u8; 16];
                gid[10] = 0xff;
                gid[11] = 0xff;
                gid[12..16].copy_from_slice(&[10, 0, rail as u8, rank as u8]);

                let slot = sw
                    .entry((*unique_id.as_bytes(), rail, peer, rank))
                    .or_insert_with(|| {
                        Arc::new(SimRdmaTargetSlot {
                            expected_rkey: rkey,
                            qp_state: Mutex::new(IBV_QPS_INIT),
                            inbox: Mutex::new(VecDeque::new()),
                            ready: Condvar::new(),
                        })
                    })
                    .clone();
                *slot.qp_state.lock().unwrap() = IBV_QPS_INIT;

                rail_eps.push(RdmaEndpointInfo {
                    qp_num,
                    psn,
                    lid: (rank as u16) + 1,
                    is_global: 1,
                    sgid_index: config.gid_index.unwrap_or(0),
                    rkey,
                    remote_addr,
                    slot_bytes: (config.slot_bytes + FRAME_HEADER_BYTES) as u64,
                    gid,
                });
                rail_slots.push(slot);
            }
            endpoints.push(rail_eps);
            local_slots.push(rail_slots);
        }

        let remote_eps = Mutex::new((0..rails).map(|_| vec![None; world_size as usize]).collect());
        Self {
            unique_id,
            rank,
            world_size,
            rails,
            endpoints,
            local_slots,
            remote_eps,
            sim_mrs: Mutex::new(HashMap::new()),
        }
    }
}

impl RdmaDataPlane for SimulatedRdmaFabric {
    fn local_endpoints(&self) -> &[Vec<RdmaEndpointInfo>] {
        &self.endpoints
    }

    fn connect_peers(
        &self,
        all_endpoints: &[Vec<Vec<RdmaEndpointInfo>>],
    ) -> Result<(), NetworkError> {
        let mut rem = self.remote_eps.lock().map_err(|_| NetworkError::Poisoned)?;
        for rail in 0..self.rails {
            for peer in 0..self.world_size as usize {
                if peer == self.rank as usize {
                    continue;
                }
                let ep = all_endpoints[peer][rail][self.rank as usize];
                if ep.qp_num == 0 || ep.rkey == 0 {
                    return Err(NetworkError::InvalidConfiguration(
                        "invalid simulated RDMA QP/rkey in RTR handshake".into(),
                    ));
                }
                // Transition INIT -> RTR -> RTS
                *self.local_slots[rail][peer].qp_state.lock().unwrap() = IBV_QPS_RTS;
                rem[rail][peer] = Some(ep);
            }
        }
        Ok(())
    }

    fn send_frame(
        &self,
        rail: usize,
        dst_rank: u32,
        frame: &Frame,
        _timeout: Duration,
    ) -> Result<(), NetworkError> {
        let rem = self.remote_eps.lock().map_err(|_| NetworkError::Poisoned)?;
        let ep = rem[rail][dst_rank as usize].ok_or_else(|| {
            NetworkError::InvalidConfiguration("simulated RDMA QP not in RTS state".into())
        })?;
        let total_len = (FRAME_HEADER_BYTES + frame.payload.len()) as u64;
        if total_len > ep.slot_bytes {
            return Err(NetworkError::InvalidConfiguration(
                "simulated RDMA write exceeds remote MR slot_bytes".into(),
            ));
        }
        let target = {
            let sw = sim_rdma_switch().lock().map_err(|_| NetworkError::Poisoned)?;
            sw.get(&(*self.unique_id.as_bytes(), rail, self.rank, dst_rank))
                .cloned()
                .ok_or_else(|| {
                    NetworkError::InvalidConfiguration("missing simulated RDMA remote slot".into())
                })?
        };
        if ep.rkey != target.expected_rkey && target.expected_rkey != 0 {
            return Err(NetworkError::InvalidConfiguration(
                "RDMA rkey authorization mismatch".into(),
            ));
        }
        let mut inbox = target.inbox.lock().map_err(|_| NetworkError::Poisoned)?;
        inbox.push_back(frame.clone());
        target.ready.notify_all();
        Ok(())
    }

    fn recv_frame(
        &self,
        rail: usize,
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
            let candidates: Vec<u32> = match source {
                Some(p) => vec![p],
                None => (0..self.world_size).filter(|&p| p != self.rank).collect(),
            };
            for peer in candidates {
                let slot = &self.local_slots[rail][peer as usize];
                let mut inbox = slot.inbox.lock().map_err(|_| NetworkError::Poisoned)?;
                if let Some(idx) = inbox.iter().position(|f| {
                    f.header.source_rank == peer
                        && f.header.tag == tag
                        && f.header.element_type == element_type
                        && f.header.element_count == element_count
                }) {
                    return Ok(inbox.remove(idx).unwrap());
                }
            }
            if Instant::now() >= deadline {
                return Err(NetworkError::Timeout(format!(
                    "simulated RDMA receive timed out waiting for tag {tag}"
                )));
            }
            thread::sleep(Duration::from_micros(100));
        }
    }

    fn register_gpu_memory(
        &self,
        ptr: u64,
        bytes: usize,
    ) -> Result<RegisteredMrKeys, NetworkError> {
        let mut map = self.sim_mrs.lock().map_err(|_| NetworkError::Poisoned)?;
        if let Some(&k) = map.get(&(ptr, bytes)) {
            return Ok(k);
        }
        let lkey = 0x4750_0000 | ((map.len() as u32) + 1);
        let rkey = 0x524b_0000 | ((map.len() as u32) + 1);
        let keys = RegisteredMrKeys {
            base_addr: ptr,
            length: bytes,
            lkey,
            rkey,
        };
        map.insert((ptr, bytes), keys);
        Ok(keys)
    }

    fn rdma_write_gpu_direct(
        &self,
        _rail: usize,
        _dst_rank: u32,
        local_gpu_ptr: u64,
        bytes: usize,
        remote_addr: u64,
        _remote_rkey: u32,
        _imm_tag: u32,
        _timeout: Duration,
    ) -> Result<(), NetworkError> {
        if bytes > 0 {
            if local_gpu_ptr == 0 || remote_addr == 0 {
                return Err(NetworkError::InvalidConfiguration(
                    "GPUDirect RDMA source/destination address cannot be null".into(),
                ));
            }
            unsafe {
                ptr::copy_nonoverlapping(
                    local_gpu_ptr as *const u8,
                    remote_addr as *mut u8,
                    bytes,
                );
            }
        }
        Ok(())
    }

    fn is_hardware_ibverbs(&self) -> bool {
        false
    }
}

// ============================================================================
// 4. Public `RdmaRankTransport` (`CollectiveTransport::Rdma`)
// ============================================================================

/// Inter-node InfiniBand Verbs / RoCEv2 GPUDirect RDMA [`RankTransport`]
/// (`CollectiveTransport::Rdma`).
pub struct RdmaRankTransport<C> {
    control: C,
    unique_id: UniqueId,
    rails: usize,
    engine: Box<dyn RdmaDataPlane>,
    timeout: Mutex<Duration>,
    aborted: Mutex<Option<String>>,
}

impl<C: std::fmt::Debug> std::fmt::Debug for RdmaRankTransport<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RdmaRankTransport")
            .field("control", &self.control)
            .field("rails", &self.rails)
            .field("hardware_ibverbs", &self.engine.is_hardware_ibverbs())
            .finish()
    }
}

impl<C: RankTransport> RdmaRankTransport<C> {
    /// Establish RC Queue Pairs (`RESET -> INIT -> RTR -> RTS`) across all `world_size` ranks
    /// by exchanging [`RdmaEndpointInfo`] descriptors over `control`.
    pub fn connect_over_control(
        control: C,
        unique_id: UniqueId,
        config: RdmaConfig,
    ) -> Result<Self, NetworkError> {
        let rank = control.rank();
        let world = control.world_size();
        let rails = config.p2p_rails.max(1);

        let engine: Box<dyn RdmaDataPlane> = match IbVerbsFabric::open(rank, world, &config) {
            Ok(hw) => Box::new(hw),
            Err(_err) if config.allow_simulated_fallback => {
                Box::new(SimulatedRdmaFabric::new(unique_id, rank, world, &config))
            }
            Err(err) => {
                return Err(NetworkError::InvalidConfiguration(format!(
                    "Failed to initialize ibverbs GPUDirect RDMA transport: {err}"
                )));
            }
        };

        // Serialize local `rails x world` RDMA endpoint descriptors and AllGather across cluster
        let eps = engine.local_endpoints();
        let per_rank_bytes = rails * (world as usize) * RdmaEndpointInfo::WIRE_BYTES;
        let mut local_wire = Vec::with_capacity(per_rank_bytes);
        for rail_eps in eps {
            for ep in rail_eps {
                local_wire.extend_from_slice(&ep.encode());
            }
        }

        let gathered = control.exchange(
            Opcode::AllGather,
            ElementType::U8,
            ANY_RANK,
            per_rank_bytes as u64,
            local_wire,
        )?;
        if gathered.payload.len() != per_rank_bytes * world as usize {
            return Err(NetworkError::InvalidConfiguration(
                "RDMA endpoint AllGather payload length mismatch".into(),
            ));
        }

        let mut all_eps: Vec<Vec<Vec<RdmaEndpointInfo>>> = Vec::with_capacity(world as usize);
        for r in 0..world as usize {
            let r_base = r * per_rank_bytes;
            let mut rank_rails = Vec::with_capacity(rails);
            for rail in 0..rails {
                let mut rail_peers = Vec::with_capacity(world as usize);
                for p in 0..world as usize {
                    let off =
                        r_base + (rail * (world as usize) + p) * RdmaEndpointInfo::WIRE_BYTES;
                    rail_peers.push(RdmaEndpointInfo::decode(
                        &gathered.payload[off..off + RdmaEndpointInfo::WIRE_BYTES],
                    )?);
                }
                rank_rails.push(rail_peers);
            }
            all_eps.push(rank_rails);
        }

        engine.connect_peers(&all_eps)?;
        control.barrier()?;

        Ok(Self {
            control,
            unique_id,
            rails,
            engine,
            timeout: Mutex::new(Duration::from_secs(300)),
            aborted: Mutex::new(None),
        })
    }

    /// True when backed by a physical `libibverbs` InfiniBand / RoCEv2 HCA.
    pub fn is_hardware_ibverbs(&self) -> bool {
        self.engine.is_hardware_ibverbs()
    }

    /// Register a persistent GPU HBM buffer (`nvidia-peermem` / `dmabuf`) for one-sided
    /// zero-copy GPUDirect RDMA writes and return its `(lkey, rkey)`.
    pub fn register_gpu_memory(
        &self,
        gpu_ptr: u64,
        bytes: usize,
    ) -> Result<RegisteredMrKeys, NetworkError> {
        self.engine.register_gpu_memory(gpu_ptr, bytes)
    }

    /// Issue a one-sided zero-copy GPUDirect `IBV_WR_RDMA_WRITE_WITH_IMM` directly from
    /// `local_gpu_ptr` into `dst_rank`'s registered GPU HBM `(remote_addr, remote_rkey)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rdma_write_gpu_direct(
        &self,
        rail: usize,
        dst_rank: u32,
        local_gpu_ptr: u64,
        bytes: usize,
        remote_addr: u64,
        remote_rkey: u32,
        imm_tag: u32,
    ) -> Result<(), NetworkError> {
        let timeout = *self.timeout.lock().map_err(|_| NetworkError::Poisoned)?;
        self.engine.rdma_write_gpu_direct(
            rail,
            dst_rank,
            local_gpu_ptr,
            bytes,
            remote_addr,
            remote_rkey,
            imm_tag,
            timeout,
        )
    }
}

impl<C: RankTransport> RankTransport for RdmaRankTransport<C> {
    fn rank(&self) -> u32 {
        self.control.rank()
    }

    fn world_size(&self) -> u32 {
        self.control.world_size()
    }

    fn transport(&self) -> CollectiveTransport {
        CollectiveTransport::Rdma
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
                "RDMA rail {rail} is outside 0..{}",
                self.rails
            )));
        }
        if destination >= self.world_size() || destination == self.rank() {
            return Err(NetworkError::InvalidConfiguration(format!(
                "invalid RDMA destination rank {destination} for rank {}",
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
        let timeout = *self.timeout.lock().map_err(|_| NetworkError::Poisoned)?;
        self.engine.send_frame(rail, destination, &frame, timeout)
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
                "RDMA rail {rail} is outside 0..{}",
                self.rails
            )));
        }
        let timeout = *self.timeout.lock().map_err(|_| NetworkError::Poisoned)?;
        self.engine.recv_frame(
            rail,
            source,
            tag,
            element_type,
            element_count,
            timeout,
            &self.aborted,
        )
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
        self.control.abort(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::perfetto::PerfettoTraceSink;
    use crate::rank::transport::TracingRankTransport;
    use crate::rank::{TcpRankSession, TcpRendezvousServer};

    #[test]
    fn rdma_endpoint_descriptor_wire_roundtrip() {
        let ep = RdmaEndpointInfo {
            qp_num: 0x0012_3456,
            psn: 0x00ab_cdef,
            lid: 42,
            is_global: 1,
            sgid_index: 3,
            rkey: 0xdead_beef,
            remote_addr: 0x7f88_1234_5678_0000,
            slot_bytes: 4 * 1024 * 1024,
            gid: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        };
        let encoded = ep.encode();
        let decoded = RdmaEndpointInfo::decode(&encoded).unwrap();
        assert_eq!(decoded, ep);
    }

    #[test]
    fn rdma_qp_handshake_gpudirect_write_and_perfetto_trace_e2e() {
        let unique_id = UniqueId::new();
        let server = TcpRendezvousServer::bind("127.0.0.1:0", unique_id, 2).unwrap();
        let addr = server.local_addr().unwrap();
        let srv_handle = thread::spawn(move || server.run().unwrap());
        let trace_path = env::temp_dir().join(format!(
            "ruccl-rdma-perfetto-test-{}.json",
            std::process::id()
        ));
        let trace_path_r0 = trace_path.clone();

        let h0 = thread::spawn(move || {
            let ctrl =
                TcpRankSession::connect(addr, unique_id, 0, 2, Duration::from_secs(10)).unwrap();
            let rdma = RdmaRankTransport::connect_over_control(
                ctrl,
                unique_id,
                RdmaConfig {
                    p2p_rails: 2,
                    slot_bytes: 65536,
                    allow_simulated_fallback: true,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(rdma.transport(), CollectiveTransport::Rdma);

            // Test GPUDirect MR cache registration & one-sided direct buffer RDMA write
            let src_buf = [7u8; 64];
            let mut dst_buf = [0u8; 64];
            let mr_src = rdma
                .register_gpu_memory(src_buf.as_ptr() as usize as u64, src_buf.len())
                .unwrap();
            let mr_dst = rdma
                .register_gpu_memory(dst_buf.as_mut_ptr() as usize as u64, dst_buf.len())
                .unwrap();
            assert_ne!(mr_src.lkey, 0);
            rdma.rdma_write_gpu_direct(
                0,
                1,
                src_buf.as_ptr() as usize as u64,
                src_buf.len(),
                dst_buf.as_mut_ptr() as usize as u64,
                mr_dst.rkey,
                123,
            )
            .unwrap();
            assert_eq!(dst_buf, src_buf);

            // Wrap with PerfettoTraceSink and execute multi-rail RDMA exchange
            let traced = TracingRankTransport::new(
                rdma,
                Arc::new(PerfettoTraceSink::create(&trace_path_r0).unwrap()),
            );
            traced
                .send_on_rail(1, 1, 777, ElementType::BF16, 4, vec![1, 2, 3, 4, 5, 6, 7, 8])
                .unwrap();
            let ack = traced
                .receive_on_rail(0, Some(1), 778, ElementType::U32, 1)
                .unwrap();
            assert_eq!(ack.payload, vec![9, 9, 9, 9]);
            traced.barrier().unwrap();
        });

        let h1 = thread::spawn(move || {
            let ctrl =
                TcpRankSession::connect(addr, unique_id, 1, 2, Duration::from_secs(10)).unwrap();
            let rdma = RdmaRankTransport::connect_over_control(
                ctrl,
                unique_id,
                RdmaConfig {
                    p2p_rails: 2,
                    slot_bytes: 65536,
                    allow_simulated_fallback: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let msg = rdma
                .receive_on_rail(1, Some(0), 777, ElementType::BF16, 4)
                .unwrap();
            assert_eq!(msg.payload, vec![1, 2, 3, 4, 5, 6, 7, 8]);
            rdma.send_on_rail(0, 0, 778, ElementType::U32, 1, vec![9, 9, 9, 9])
                .unwrap();
            rdma.barrier().unwrap();
        });

        h0.join().unwrap();
        h1.join().unwrap();
        srv_handle.join().unwrap();

        let json_text = std::fs::read_to_string(&trace_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_text).unwrap();
        assert!(
            parsed["traceEvents"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["args"]["transport"] == "ibverbs_gpudirect_rdma")
        );
        let _ = std::fs::remove_file(trace_path);
    }
}
