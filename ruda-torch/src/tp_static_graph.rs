//! Graph-capturable One-Shot P2P Tensor-Parallel AllReduce kernels, P2P/IPC channels,
//! and lock-free persistent multi-GPU `StaticGraph` parallel replay runner.
//!
//! Designed for sub-millisecond multi-GPU TP decode:
//! - Intra-process multi-GPU (`ruda:0..W-1`) enables direct `cuCtxEnablePeerAccess` across peers.
//! - Multi-process intra-node TP exchanges 64-byte `CUipcMemHandle` tickets via `PeerBuffer`.
//! - Both produce a 24-word `int64` (`[u64; 24]`) GPU communicator descriptor tensor bound
//!   directly into `StaticGraph` nodes `219` (`tp_all_reduce`) and `220` (`tp_residual_all_reduce`),
//!   allowing full 32+ layer Transformer TP decode (including AllReduces) to execute inside a
//!   single `CudaGraph` (`CUgraphExec`) per GPU with zero CPU barrier synchronization.

use super::*;
use super::graph_contract::{NodeSpec, decode_tp_residual_scalar};
use super::static_graph::{NativeStaticGraph, execute_on_worker, synchronize_on_worker};
use crate::backend_runtime::peer::{MemoryTicket, PeerBuffer, enable_peer_access};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

const TP_COMM_MAGIC: u64 = 0x5255_4441_5450_4331; // "RUDATPC1"
const MAX_TP_RANKS: usize = 8;
const MAX_TP_CTAS: usize = 32;
const BLOCK_THREADS: u32 = 256;
const CTRL_WORDS_PER_SLOT: usize = 1024;

#[ruda(launch)]
pub fn tp_oneshot_allreduce_kernel<F: Float + RudaElement>(
    input: &Array<F>,
    residual: &Array<F>,
    comm: &mut Array<u64>,
    out: &mut Array<F>,
    slot: u32,
    len: u32,
    #[comptime] has_residual: bool,
) {
    let magic = comm[0];
    let world = comm[1] as u32;
    let rank = comm[2] as u32;
    let max_elems = comm[3] as usize;
    let num_slots = comm[4] as u32;
    let spin_limit = comm[5] as u32;
    let flags = comm[7];

    let bid = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let num_ctas = RUDA_COUNT_X as usize;
    let stride = num_ctas * 256usize;

    let valid = magic == 0x5255_4441_5450_4331u64
        && world >= 1u32
        && world <= 8u32
        && rank < world
        && slot < num_slots
        && (len as usize) <= max_elems
        && (world == 1u32 || (flags & 1u64) != 0u64);

    if !valid {
        if bid == 0usize && tid == 0usize {
            comm[6] = comm[6] + 1u64;
        }
    } else if world == 1u32 {
        let mut idx = bid * 256usize + tid;
        while idx < len as usize {
            if comptime!(has_residual) {
                out[idx] = F::cast_from(f32::cast_from(input[idx]) + f32::cast_from(residual[idx]));
            } else {
                out[idx] = input[idx];
            }
            idx += stride;
        }
    } else {
        let mut shared = SharedMemory::<u32>::new(2usize);
        let slot_stage_bytes = ((max_elems * 4usize + 255usize) / 256usize * 256usize) as u64;
        let slot_ctrl = (slot as usize) * 1024usize;

        let my_stage = ValuePtr::<f32, GlobalSpace, ReadWrite>::from_native(
            comm[8usize + rank as usize] + (slot as u64) * slot_stage_bytes,
        );
        let mut idx = bid * 256usize + tid;
        while idx < len as usize {
            my_stage.offset(idx).store(f32::cast_from(input[idx]));
            idx += stride;
        }

        if tid == 0usize {
            let my_step = ValuePtr::<u32, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + bid);
            let next_gen = my_step.load() + 1u32;
            my_step.store(next_gen);
            shared[0] = next_gen;
            shared[1] = 1u32;
        }
        sync_ruda();
        fence_system();

        let gen_val = shared[0];
        if tid < world as usize {
            let peer_ctrl = comm[16usize + tid];
            ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(peer_ctrl)
                .offset(slot_ctrl + 64usize + bid * 8usize + rank as usize)
                .atomic_store(gen_val);

            let my_enter = ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + 64usize + bid * 8usize + tid);
            let mut spins = 0u32;
            let mut seen = my_enter.atomic_load();
            while seen != gen_val && spins < spin_limit {
                spins += 1u32;
                seen = my_enter.atomic_load();
            }
            if seen != gen_val {
                shared[1] = 0u32;
            }
        }
        sync_ruda();
        fence_system();

        if shared[1] != 0u32 {
            let mut r_idx = bid * 256usize + tid;
            while r_idx < len as usize {
                let mut acc = 0.0f32;
                let mut peer = 0usize;
                while peer < world as usize {
                    let peer_ptr = ValuePtr::<f32, GlobalSpace>::from_native(
                        comm[8usize + peer] + (slot as u64) * slot_stage_bytes,
                    );
                    acc += peer_ptr.offset(r_idx).load();
                    peer += 1usize;
                }
                let reduced = F::cast_from(acc);
                if comptime!(has_residual) {
                    out[r_idx] =
                        F::cast_from(f32::cast_from(reduced) + f32::cast_from(residual[r_idx]));
                } else {
                    out[r_idx] = reduced;
                }
                r_idx += stride;
            }
        }
        sync_ruda();
        fence_system();

        if shared[1] != 0u32 && tid < world as usize {
            let peer_ctrl = comm[16usize + tid];
            ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(peer_ctrl)
                .offset(slot_ctrl + 320usize + bid * 8usize + rank as usize)
                .atomic_store(gen_val);

            let my_exit = ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + 320usize + bid * 8usize + tid);
            let mut spins = 0u32;
            let mut seen = my_exit.atomic_load();
            while seen != gen_val && spins < spin_limit {
                spins += 1u32;
                seen = my_exit.atomic_load();
            }
            if seen != gen_val {
                shared[1] = 0u32;
            }
        }
        sync_ruda();

        if tid == 0usize && shared[1] == 0u32 {
            comm[6] = comm[6] + 1u64;
        }
    }
}

#[ruda(launch)]
pub fn tp_twoshot_allreduce_kernel<F: Float + RudaElement>(
    input: &Array<F>,
    residual: &Array<F>,
    comm: &mut Array<u64>,
    out: &mut Array<F>,
    slot: u32,
    len: u32,
    #[comptime] has_residual: bool,
) {
    let magic = comm[0];
    let world = comm[1] as u32;
    let rank = comm[2] as u32;
    let max_elems = comm[3] as usize;
    let num_slots = comm[4] as u32;
    let spin_limit = comm[5] as u32;
    let flags = comm[7];

    let bid = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let num_ctas = RUDA_COUNT_X as usize;
    let stride = num_ctas * 256usize;

    let valid = magic == 0x5255_4441_5450_4331u64
        && world >= 1u32
        && world <= 8u32
        && rank < world
        && slot < num_slots
        && (len as usize) <= max_elems
        && (world == 1u32 || (flags & 1u64) != 0u64);

    if !valid {
        if bid == 0usize && tid == 0usize {
            comm[6] = comm[6] + 1u64;
        }
    } else if world == 1u32 {
        let mut idx = bid * 256usize + tid;
        while idx < len as usize {
            if comptime!(has_residual) {
                out[idx] = F::cast_from(f32::cast_from(input[idx]) + f32::cast_from(residual[idx]));
            } else {
                out[idx] = input[idx];
            }
            idx += stride;
        }
    } else {
        let mut shared = SharedMemory::<u32>::new(2usize);
        let slot_stage_bytes = ((max_elems * 4usize + 255usize) / 256usize * 256usize) as u64;
        let slot_ctrl = (slot as usize) * 1024usize;
        let w = world as usize;

        let my_stage = ValuePtr::<f32, GlobalSpace, ReadWrite>::from_native(
            comm[8usize + rank as usize] + (slot as u64) * slot_stage_bytes,
        );
        let mut idx = bid * 256usize + tid;
        while idx < len as usize {
            my_stage.offset(idx).store(f32::cast_from(input[idx]));
            idx += stride;
        }

        if tid == 0usize {
            let my_step = ValuePtr::<u32, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + bid);
            let next_gen = my_step.load() + 1u32;
            my_step.store(next_gen);
            shared[0] = next_gen;
            shared[1] = 1u32;
        }
        sync_ruda();
        fence_system();

        // Phase 1 Enter barrier: confirm all peers staged their local shard for this CTA's slice.
        let gen_val = shared[0];
        if tid < w {
            let peer_ctrl = comm[16usize + tid];
            ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(peer_ctrl)
                .offset(slot_ctrl + 64usize + bid * 8usize + rank as usize)
                .atomic_store(gen_val);

            let my_enter = ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + 64usize + bid * 8usize + tid);
            let mut spins = 0u32;
            let mut seen = my_enter.atomic_load();
            while seen != gen_val && spins < spin_limit {
                spins += 1u32;
                seen = my_enter.atomic_load();
            }
            if seen != gen_val {
                shared[1] = 0u32;
            }
        }
        sync_ruda();
        fence_system();

        // Compute contiguous local element count owned by CTA `bid`.
        let total_len = len as usize;
        let total_full_blks = total_len / 256usize;
        let rem = total_len % 256usize;
        let mut full_for_bid = 0usize;
        if bid < total_full_blks {
            full_for_bid = (total_full_blks - 1usize - bid) / num_ctas + 1usize;
        }
        let mut tail_for_bid = 0usize;
        if rem > 0usize && (total_full_blks % num_ctas) == bid {
            tail_for_bid = rem;
        }
        let my_elems = full_for_bid * 256usize + tail_for_bid;
        let chunk_elems = (my_elems + w - 1usize) / w;

        // Shot 1 (Reduce-Scatter): rank `r` reduces ONLY chunk `r` in-place into `my_stage`.
        if shared[1] != 0u32 && my_elems > 0usize && chunk_elems > 0usize {
            let chunk_start = (rank as usize) * chunk_elems;
            let mut chunk_end = chunk_start + chunk_elems;
            if chunk_end > my_elems {
                chunk_end = my_elems;
            }
            let mut local_idx = chunk_start + tid;
            while local_idx < chunk_end {
                let local_blk = local_idx / 256usize;
                let lane = local_idx % 256usize;
                let g_idx = (bid + local_blk * num_ctas) * 256usize + lane;
                let mut acc = 0.0f32;
                let mut peer = 0usize;
                while peer < w {
                    let peer_ptr = ValuePtr::<f32, GlobalSpace>::from_native(
                        comm[8usize + peer] + (slot as u64) * slot_stage_bytes,
                    );
                    acc += peer_ptr.offset(g_idx).load();
                    peer += 1usize;
                }
                my_stage.offset(g_idx).store(acc);
                local_idx += 256usize;
            }
        }
        sync_ruda();
        fence_system();

        // Phase 2 Mid barrier: confirm each rank completed Reduce-Scatter on its owned chunk.
        if shared[1] != 0u32 && tid < w {
            let peer_ctrl = comm[16usize + tid];
            ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(peer_ctrl)
                .offset(slot_ctrl + 576usize + bid * 8usize + rank as usize)
                .atomic_store(gen_val);

            let my_mid = ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + 576usize + bid * 8usize + tid);
            let mut spins = 0u32;
            let mut seen = my_mid.atomic_load();
            while seen != gen_val && spins < spin_limit {
                spins += 1u32;
                seen = my_mid.atomic_load();
            }
            if seen != gen_val {
                shared[1] = 0u32;
            }
        }
        sync_ruda();
        fence_system();

        // Shot 2 (All-Gather + optional fused Residual): 1 remote P2P read per element!
        if shared[1] != 0u32 && my_elems > 0usize && chunk_elems > 0usize {
            let mut local_idx = tid;
            while local_idx < my_elems {
                let owner_peer = local_idx / chunk_elems;
                let local_blk = local_idx / 256usize;
                let lane = local_idx % 256usize;
                let g_idx = (bid + local_blk * num_ctas) * 256usize + lane;
                let owner_ptr = ValuePtr::<f32, GlobalSpace>::from_native(
                    comm[8usize + owner_peer] + (slot as u64) * slot_stage_bytes,
                );
                let reduced = F::cast_from(owner_ptr.offset(g_idx).load());
                if comptime!(has_residual) {
                    out[g_idx] =
                        F::cast_from(f32::cast_from(reduced) + f32::cast_from(residual[g_idx]));
                } else {
                    out[g_idx] = reduced;
                }
                local_idx += 256usize;
            }
        }
        sync_ruda();
        fence_system();

        // Phase 3 Exit barrier: ensure all peers read reduced chunks before next replay overwrites stage.
        if shared[1] != 0u32 && tid < w {
            let peer_ctrl = comm[16usize + tid];
            ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(peer_ctrl)
                .offset(slot_ctrl + 320usize + bid * 8usize + rank as usize)
                .atomic_store(gen_val);

            let my_exit = ValuePtr::<Atomic<u32>, GlobalSpace, ReadWrite>::from_native(
                comm[16usize + rank as usize],
            )
            .offset(slot_ctrl + 320usize + bid * 8usize + tid);
            let mut spins = 0u32;
            let mut seen = my_exit.atomic_load();
            while seen != gen_val && spins < spin_limit {
                spins += 1u32;
                seen = my_exit.atomic_load();
            }
            if seen != gen_val {
                shared[1] = 0u32;
            }
        }
        sync_ruda();

        if tid == 0usize && shared[1] == 0u32 {
            comm[6] = comm[6] + 1u64;
        }
    }
}

pub(super) fn prepare_graph_node(
    state_client: &ComputeClient<CudaRuntime>,
    ts: &[View],
    n: &NodeSpec,
    output: usize,
) -> PreparedKernel<CudaRuntime> {
    let input = &ts[n.a as usize];
    let out = &ts[output];
    let two_shot = n.op == 221 || n.op == 222;
    let (has_residual, residual, comm, slot) = if n.op == 219 || n.op == 221 {
        (false, input, &ts[n.b as usize], n.scalar as u32)
    } else {
        let (slot_id, comm_idx) = decode_tp_residual_scalar(n.scalar);
        (true, &ts[n.b as usize], &ts[comm_idx], slot_id)
    };
    assert_eq!(comm.dtype, 4, "TP comm descriptor must be int64");
    assert_eq!(comm.len, 24, "TP comm descriptor must have 24 words");
    let len = u32::try_from(out.len).expect("TP all-reduce length exceeds u32");
    let ctas = (out.len.div_ceil(BLOCK_THREADS as usize)).clamp(1, MAX_TP_CTAS) as u32;
    let grid = RudaCount::Static(ctas, 1, 1);
    let block = RudaDim::new_1d(BLOCK_THREADS);
    macro_rules! prep {
        ($ty:ty) => {
            if two_shot {
                unsafe {
                    tp_twoshot_allreduce_kernel::prepare::<$ty, CudaRuntime>(
                        state_client,
                        grid,
                        block,
                        input.array_arg(),
                        residual.array_arg(),
                        comm.array_arg(),
                        out.array_arg(),
                        slot,
                        len,
                        has_residual,
                    )
                }
            } else {
                unsafe {
                    tp_oneshot_allreduce_kernel::prepare::<$ty, CudaRuntime>(
                        state_client,
                        grid,
                        block,
                        input.array_arg(),
                        residual.array_arg(),
                        comm.array_arg(),
                        out.array_arg(),
                        slot,
                        len,
                        has_residual,
                    )
                }
            }
        };
    }
    match input.dtype {
        0 => prep!(f32),
        1 => prep!(f16),
        2 => prep!(bf16),
        _ => panic!("TP all-reduce supports FP32, FP16 and BF16"),
    }
}

pub struct TpChannel {
    device: usize,
    rank: usize,
    world: usize,
    max_elements: usize,
    num_slots: usize,
    spin_limit: u64,
    p2p_direct: bool,
    staging: PeerBuffer,
    control: PeerBuffer,
    _imported_staging: Vec<PeerBuffer>,
    _imported_control: Vec<PeerBuffer>,
    staging_ptrs: [u64; MAX_TP_RANKS],
    control_ptrs: [u64; MAX_TP_RANKS],
}

impl TpChannel {
    fn slot_staging_bytes(max_elements: usize) -> usize {
        max_elements
            .checked_mul(4)
            .expect("TP staging element bytes overflow")
            .div_ceil(256)
            * 256
    }

    fn total_staging_bytes(max_elements: usize, num_slots: usize) -> usize {
        Self::slot_staging_bytes(max_elements)
            .checked_mul(num_slots)
            .expect("TP staging total bytes overflow")
            .max(256)
    }

    fn total_control_bytes(num_slots: usize) -> usize {
        num_slots
            .checked_mul(CTRL_WORDS_PER_SLOT * 4)
            .expect("TP control bytes overflow")
            .max(4096)
    }

    fn write_descriptor_words(&self, out: &mut [u64; 24]) {
        out[0] = TP_COMM_MAGIC;
        out[1] = self.world as u64;
        out[2] = self.rank as u64;
        out[3] = self.max_elements as u64;
        out[4] = self.num_slots as u64;
        out[5] = self.spin_limit;
        out[6] = 0;
        out[7] = u64::from(self.p2p_direct);
        out[8..16].copy_from_slice(&self.staging_ptrs);
        out[16..24].copy_from_slice(&self.control_ptrs);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerMode {
    Idle,
    Replay,
    Eager,
    Synchronize,
    Shutdown,
}

struct ParallelCoordinator {
    generation: u64,
    mode: WorkerMode,
    completed: usize,
    first_error: Option<String>,
}

pub struct MultiDeviceTpRunner {
    world: usize,
    shared: Arc<(Mutex<ParallelCoordinator>, Condvar, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl MultiDeviceTpRunner {
    fn new(graphs: Vec<usize>) -> Self {
        let world = graphs.len();
        assert!((1..=MAX_TP_RANKS).contains(&world), "TP runner requires 1..=8 graphs");
        let shared = Arc::new((
            Mutex::new(ParallelCoordinator {
                generation: 0,
                mode: WorkerMode::Idle,
                completed: 0,
                first_error: None,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(world);
        for (idx, raw_ptr) in graphs.into_iter().enumerate() {
            let shared_clone = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("ruda-tp-graph-{idx}"))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    let (lock, wake_workers, wake_caller) = &*shared_clone;
                    loop {
                        let mode = {
                            let mut coord = lock.lock().expect("TP coordinator mutex poisoned");
                            while coord.generation == seen_gen {
                                coord = wake_workers
                                    .wait(coord)
                                    .expect("TP coordinator condvar poisoned");
                            }
                            seen_gen = coord.generation;
                            coord.mode
                        };
                        if mode == WorkerMode::Shutdown {
                            break;
                        }
                        let graph = unsafe { &*(raw_ptr as *const NativeStaticGraph) };
                        let outcome = match mode {
                            WorkerMode::Replay => execute_on_worker(graph, false),
                            WorkerMode::Eager => execute_on_worker(graph, true),
                            WorkerMode::Synchronize => synchronize_on_worker(graph),
                            WorkerMode::Idle | WorkerMode::Shutdown => Ok(()),
                        };
                        let mut coord = lock.lock().expect("TP coordinator mutex poisoned");
                        if let Err(err) = outcome
                            && coord.first_error.is_none()
                        {
                            coord.first_error = Some(format!("TP rank {idx}: {err}"));
                        }
                        coord.completed += 1;
                        if coord.completed == world {
                            wake_caller.notify_one();
                        }
                    }
                })
                .expect("failed to spawn RUDA TP graph worker thread");
            workers.push(handle);
        }
        Self {
            world,
            shared,
            workers,
        }
    }

    fn dispatch(&self, mode: WorkerMode) -> Result<(), String> {
        let (lock, wake_workers, wake_caller) = &*self.shared;
        let mut coord = lock.lock().map_err(|_| "TP coordinator mutex poisoned".to_string())?;
        coord.completed = 0;
        coord.first_error = None;
        coord.mode = mode;
        coord.generation += 1;
        wake_workers.notify_all();
        while coord.completed < self.world {
            coord = wake_caller
                .wait(coord)
                .map_err(|_| "TP coordinator condvar poisoned".to_string())?;
        }
        coord.mode = WorkerMode::Idle;
        if let Some(err) = coord.first_error.take() {
            return Err(err);
        }
        Ok(())
    }

    fn shutdown(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let (lock, wake_workers, _) = &*self.shared;
            if let Ok(mut coord) = lock.lock() {
                coord.mode = WorkerMode::Shutdown;
                coord.generation += 1;
                wake_workers.notify_all();
            }
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for MultiDeviceTpRunner {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_tp_graph_api_version() -> u32 {
    1
}

/// Manage P2P and CUDA-IPC TP AllReduce channels:
/// - `op == 0`: build in-process multi-GPU channel group across `world` (`1..=8`) logical `ruda` devices.
///   `devices` points to `world` `u32` ordinals, `channels_out` receives `world` `*mut TpChannel` pointers,
///   `words_out` receives `world * 24` `u64` descriptor words, and `*status_out` receives `u64::from(p2p_direct)`.
/// - `op == 1`: build single-rank multi-process IPC channel on `devices[0]` (`rank = rank_arg`, `world = world_arg`).
///   `channels_out[0]` receives `*mut TpChannel`, `tickets_out` receives 128 bytes (`staging` + `control` tickets).
/// - `op == 2`: connect multi-process IPC peers on `channels_out[0]` using `tickets_in` (`world * 128` bytes),
///   writing 24 `u64` descriptor words into `words_out` and `1` into `*status_out`.
/// - `op == 3`: reset all control barrier counters to zero on `channels_out[0]` (after explicit synchronization).
/// - `op == 4`: destroy `channels_out[0]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_tp_channel(
    op: u32,
    world_arg: u32,
    rank_arg: u32,
    devices: *const u32,
    max_elements: usize,
    num_slots: usize,
    spin_limit: u64,
    tickets_in: *const u8,
    tickets_out: *mut u8,
    channels_io: *mut *mut TpChannel,
    words_out: *mut u64,
    status_out: *mut u64,
) -> i32 {
    checked(|| {
        match op {
            0 => {
                let world = world_arg as usize;
                assert!((1..=MAX_TP_RANKS).contains(&world), "TP group requires 1..=8 devices");
                assert!(max_elements > 0 && max_elements <= u32::MAX as usize, "invalid TP max_elements");
                assert!((1..=32768).contains(&num_slots), "TP num_slots must be in 1..=32768");
                assert!(!devices.is_null() && !channels_io.is_null() && !words_out.is_null() && !status_out.is_null());
                let ordinals = unsafe { std::slice::from_raw_parts(devices, world) };
                let count = device_count();
                for (i, &dev) in ordinals.iter().enumerate() {
                    assert!((dev as usize) < count, "TP device ordinal {dev} out of range 0..{}", count - 1);
                    assert!(!ordinals[..i].contains(&dev), "TP group requires distinct RUDA devices");
                }

                let clients: Vec<ComputeClient<CudaRuntime>> =
                    ordinals.iter().map(|&d| client_for(d as usize)).collect();
                let mut p2p_ok = true;
                for i in 0..world {
                    for j in 0..world {
                        if i != j {
                            let ok = enable_peer_access(&clients[i], &clients[j])
                                .expect("CUDA peer access query failed");
                            if !ok {
                                p2p_ok = false;
                            }
                        }
                    }
                }

                let staging_bytes = TpChannel::total_staging_bytes(max_elements, num_slots);
                let control_bytes = TpChannel::total_control_bytes(num_slots);
                let mut stagings = Vec::with_capacity(world);
                let mut controls = Vec::with_capacity(world);
                let mut staging_ptrs = [0u64; MAX_TP_RANKS];
                let mut control_ptrs = [0u64; MAX_TP_RANKS];
                for r in 0..world {
                    let s_buf = PeerBuffer::allocate(&clients[r], staging_bytes)
                        .expect("TP P2P staging allocation failed");
                    s_buf.zero_fill().expect("TP P2P staging zero_fill failed");
                    let c_buf = PeerBuffer::allocate(&clients[r], control_bytes)
                        .expect("TP P2P control allocation failed");
                    c_buf.zero_fill().expect("TP P2P control zero_fill failed");
                    staging_ptrs[r] = s_buf.address();
                    control_ptrs[r] = c_buf.address();
                    stagings.push(s_buf);
                    controls.push(c_buf);
                }

                let spin = if spin_limit == 0 { 50_000_000 } else { spin_limit };
                let out_channels = unsafe { std::slice::from_raw_parts_mut(channels_io, world) };
                let out_words = unsafe { std::slice::from_raw_parts_mut(words_out, world * 24) };
                for (r, ((s_buf, c_buf), &dev)) in stagings
                    .into_iter()
                    .zip(controls)
                    .zip(ordinals.iter())
                    .enumerate()
                {
                    let ch = TpChannel {
                        device: dev as usize,
                        rank: r,
                        world,
                        max_elements,
                        num_slots,
                        spin_limit: spin,
                        p2p_direct: p2p_ok,
                        staging: s_buf,
                        control: c_buf,
                        _imported_staging: Vec::new(),
                        _imported_control: Vec::new(),
                        staging_ptrs,
                        control_ptrs,
                    };
                    let mut words = [0u64; 24];
                    ch.write_descriptor_words(&mut words);
                    out_words[r * 24..(r + 1) * 24].copy_from_slice(&words);
                    out_channels[r] = Box::into_raw(Box::new(ch));
                }
                unsafe {
                    *status_out = u64::from(p2p_ok);
                }
            }
            1 => {
                let world = world_arg as usize;
                let rank = rank_arg as usize;
                assert!((1..=MAX_TP_RANKS).contains(&world) && rank < world, "invalid IPC TP rank/world");
                assert!(max_elements > 0 && max_elements <= u32::MAX as usize, "invalid TP max_elements");
                assert!((1..=32768).contains(&num_slots), "TP num_slots must be in 1..=32768");
                assert!(!devices.is_null() && !tickets_out.is_null() && !channels_io.is_null());
                let dev = unsafe { *devices } as usize;
                assert!(dev < device_count(), "TP device ordinal out of range");

                let c = client_for(dev);
                let staging_bytes = TpChannel::total_staging_bytes(max_elements, num_slots);
                let control_bytes = TpChannel::total_control_bytes(num_slots);
                let s_buf = PeerBuffer::allocate(&c, staging_bytes).expect("TP IPC staging alloc failed");
                s_buf.zero_fill().expect("TP IPC staging zero_fill failed");
                let c_buf = PeerBuffer::allocate(&c, control_bytes).expect("TP IPC control alloc failed");
                c_buf.zero_fill().expect("TP IPC control zero_fill failed");
                let s_ticket = s_buf.export().expect("TP IPC staging export failed");
                let c_ticket = c_buf.export().expect("TP IPC control export failed");

                let out_bytes = unsafe { std::slice::from_raw_parts_mut(tickets_out, 128) };
                out_bytes[..64].copy_from_slice(&s_ticket.handle);
                out_bytes[64..128].copy_from_slice(&c_ticket.handle);

                let mut staging_ptrs = [0u64; MAX_TP_RANKS];
                let mut control_ptrs = [0u64; MAX_TP_RANKS];
                staging_ptrs[rank] = s_buf.address();
                control_ptrs[rank] = c_buf.address();
                let ch = TpChannel {
                    device: dev,
                    rank,
                    world,
                    max_elements,
                    num_slots,
                    spin_limit: if spin_limit == 0 { 50_000_000 } else { spin_limit },
                    p2p_direct: world == 1,
                    staging: s_buf,
                    control: c_buf,
                    _imported_staging: Vec::new(),
                    _imported_control: Vec::new(),
                    staging_ptrs,
                    control_ptrs,
                };
                unsafe {
                    *channels_io = Box::into_raw(Box::new(ch));
                }
            }
            2 => {
                assert!(!channels_io.is_null() && !tickets_in.is_null() && !words_out.is_null() && !status_out.is_null());
                let ch_ptr = unsafe { *channels_io };
                assert!(!ch_ptr.is_null(), "TP IPC channel is null");
                let ch = unsafe { &mut *ch_ptr };
                let raw_tickets = unsafe { std::slice::from_raw_parts(tickets_in, ch.world * 128) };
                let c = client_for(ch.device);
                let staging_bytes = TpChannel::total_staging_bytes(ch.max_elements, ch.num_slots);
                let control_bytes = TpChannel::total_control_bytes(ch.num_slots);

                ch._imported_staging.clear();
                ch._imported_control.clear();
                for peer in 0..ch.world {
                    if peer == ch.rank {
                        ch.staging_ptrs[peer] = ch.staging.address();
                        ch.control_ptrs[peer] = ch.control.address();
                        continue;
                    }
                    let mut s_handle = [0u8; 64];
                    let mut c_handle = [0u8; 64];
                    s_handle.copy_from_slice(&raw_tickets[peer * 128..peer * 128 + 64]);
                    c_handle.copy_from_slice(&raw_tickets[peer * 128 + 64..peer * 128 + 128]);
                    let s_imp = unsafe {
                        PeerBuffer::import(
                            &c,
                            MemoryTicket {
                                handle: s_handle,
                                bytes: staging_bytes,
                            },
                        )
                    }
                    .expect("TP IPC peer staging import failed");
                    let c_imp = unsafe {
                        PeerBuffer::import(
                            &c,
                            MemoryTicket {
                                handle: c_handle,
                                bytes: control_bytes,
                            },
                        )
                    }
                    .expect("TP IPC peer control import failed");
                    ch.staging_ptrs[peer] = s_imp.address();
                    ch.control_ptrs[peer] = c_imp.address();
                    ch._imported_staging.push(s_imp);
                    ch._imported_control.push(c_imp);
                }
                ch.p2p_direct = true;
                let mut words = [0u64; 24];
                ch.write_descriptor_words(&mut words);
                let out_words = unsafe { std::slice::from_raw_parts_mut(words_out, 24) };
                out_words.copy_from_slice(&words);
                unsafe {
                    *status_out = 1;
                }
            }
            3 => {
                assert!(!channels_io.is_null());
                let ch_ptr = unsafe { *channels_io };
                assert!(!ch_ptr.is_null(), "TP channel is null");
                let ch = unsafe { &mut *ch_ptr };
                streams::device_sync_for(ch.device);
                ch.control.zero_fill().expect("TP control reset failed");
            }
            4 => {
                if !channels_io.is_null() {
                    let ch_ptr = unsafe { *channels_io };
                    if !ch_ptr.is_null() {
                        let ch = unsafe { Box::from_raw(ch_ptr) };
                        streams::device_sync_for(ch.device);
                        drop(ch);
                        unsafe {
                            *channels_io = std::ptr::null_mut();
                        }
                    }
                }
            }
            _ => panic!("unknown RUDA TP channel op {op}"),
        }
    })
}

/// Persistent worker-pool runner for multi-GPU `NativeStaticGraph` parallel replay:
/// - `op == 0`: build runner from `world` (`1..=8`) `*mut NativeStaticGraph` handles.
/// - `op == 1`: parallel `replay()` across all `world` graphs simultaneously.
/// - `op == 2`: parallel `run_eager()` across all `world` graphs simultaneously.
/// - `op == 3`: parallel `synchronize()` across all `world` graphs.
/// - `op == 4`: shutdown worker threads and destroy runner.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_tp_runner(
    op: u32,
    runner: *mut *mut MultiDeviceTpRunner,
    graphs: *const *mut NativeStaticGraph,
    world: usize,
) -> i32 {
    checked(|| {
        assert!(!runner.is_null(), "null TP runner pointer");
        match op {
            0 => {
                assert!(unsafe { (*runner).is_null() }, "TP runner already initialized");
                assert!(!graphs.is_null() && (1..=MAX_TP_RANKS).contains(&world));
                let raw = unsafe { std::slice::from_raw_parts(graphs, world) };
                let mut ptrs = Vec::with_capacity(world);
                for &g in raw {
                    assert!(!g.is_null(), "TP runner received a null NativeStaticGraph");
                    ptrs.push(g as usize);
                }
                let built = MultiDeviceTpRunner::new(ptrs);
                unsafe {
                    *runner = Box::into_raw(Box::new(built));
                }
            }
            1 => {
                let r = unsafe { (*runner).as_ref().expect("TP runner is closed") };
                r.dispatch(WorkerMode::Replay).expect("TP parallel graph replay failed");
            }
            2 => {
                let r = unsafe { (*runner).as_ref().expect("TP runner is closed") };
                r.dispatch(WorkerMode::Eager).expect("TP parallel eager run failed");
            }
            3 => {
                let r = unsafe { (*runner).as_ref().expect("TP runner is closed") };
                r.dispatch(WorkerMode::Synchronize).expect("TP parallel synchronize failed");
            }
            4 => {
                let ptr = unsafe { *runner };
                if !ptr.is_null() {
                    let mut owned = unsafe { Box::from_raw(ptr) };
                    owned.shutdown();
                    drop(owned);
                    unsafe {
                        *runner = std::ptr::null_mut();
                    }
                }
            }
            _ => panic!("unknown RUDA TP runner op {op}"),
        }
    })
}
