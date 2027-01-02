use super::*;
use ruda::runtime::memory_management::MemoryResourcePin;
use std::collections::BTreeMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

const SLAB_BYTES: usize = 1024 * 1024;
const SMALL_BYTES: usize = 64 * 1024;
const MEDIUM_SLAB_BYTES: usize = 8 * 1024 * 1024;
const MEDIUM_BYTES: usize = 2 * 1024 * 1024;
const MAX_CACHED_BLOCK_BYTES: usize = 256 * 1024 * 1024;
const MAX_CACHED_BYTES_PER_DEVICE: usize = 1024 * 1024 * 1024;
const MAX_CACHED_BLOCKS_PER_DEVICE: usize = 128;
const ALIGNMENT: usize = 256;

#[derive(Default)]
pub(super) struct DeviceMemoryLedger {
    pub allocated_current: AtomicU64,
    pub allocated_peak: AtomicU64,
    pub reserved_current: AtomicU64,
    pub reserved_peak: AtomicU64,
    pub alloc_calls: AtomicU64,
    pub cache_hits: AtomicU64,
    pub cached_free_bytes: AtomicU64,
}

impl DeviceMemoryLedger {
    fn add_allocated(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let next = self
            .allocated_current
            .fetch_add(bytes as u64, Ordering::Relaxed)
            + bytes as u64;
        self.allocated_peak.fetch_max(next, Ordering::Relaxed);
    }

    fn sub_allocated(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.allocated_current
            .fetch_sub(bytes as u64, Ordering::Relaxed);
    }

    fn add_reserved(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let next = self
            .reserved_current
            .fetch_add(bytes as u64, Ordering::Relaxed)
            + bytes as u64;
        self.reserved_peak.fetch_max(next, Ordering::Relaxed);
    }

    fn sub_reserved(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.reserved_current
            .fetch_sub(bytes as u64, Ordering::Relaxed);
    }

    fn reset_peaks(&self) {
        let cur_alloc = self.allocated_current.load(Ordering::Relaxed);
        self.allocated_peak.store(cur_alloc, Ordering::Relaxed);
        let cur_res = self.reserved_current.load(Ordering::Relaxed);
        self.reserved_peak.store(cur_res, Ordering::Relaxed);
    }
}

pub(super) struct SlabReservation {
    device: usize,
    capacity: usize,
}

impl Drop for SlabReservation {
    fn drop(&mut self) {
        ledger(self.device).sub_reserved(self.capacity);
    }
}

pub(super) struct CachedBlock {
    handle: Handle,
    address: u64,
    capacity: usize,
    pin: Option<MemoryResourcePin>,
}

pub(super) struct ExternalDeleter {
    pub callback: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    pub context: usize,
}

#[derive(Default)]
struct DeviceBlockPool {
    by_stream_size: BTreeMap<(u64, usize), Vec<CachedBlock>>,
    total_bytes: usize,
    total_blocks: usize,
}

impl DeviceBlockPool {
    fn take(&mut self, stream: u64, bucket: usize) -> Option<CachedBlock> {
        let list = self.by_stream_size.get_mut(&(stream, bucket))?;
        let block = list.pop()?;
        if list.is_empty() {
            self.by_stream_size.remove(&(stream, bucket));
        }
        self.total_bytes = self.total_bytes.saturating_sub(block.capacity);
        self.total_blocks = self.total_blocks.saturating_sub(1);
        Some(block)
    }

    fn insert(&mut self, stream: u64, block: CachedBlock) -> Vec<CachedBlock> {
        let mut evicted = Vec::new();
        while (self.total_bytes + block.capacity > MAX_CACHED_BYTES_PER_DEVICE
            || self.total_blocks + 1 > MAX_CACHED_BLOCKS_PER_DEVICE)
            && !self.by_stream_size.is_empty()
        {
            let Some((&first_key, _)) = self.by_stream_size.iter().next() else {
                break;
            };
            if let Some(list) = self.by_stream_size.get_mut(&first_key)
                && let Some(old) = list.pop()
            {
                self.total_bytes = self.total_bytes.saturating_sub(old.capacity);
                self.total_blocks = self.total_blocks.saturating_sub(1);
                evicted.push(old);
                if list.is_empty() {
                    self.by_stream_size.remove(&first_key);
                }
            } else {
                self.by_stream_size.remove(&first_key);
            }
        }
        self.total_bytes += block.capacity;
        self.total_blocks += 1;
        self.by_stream_size
            .entry((stream, block.capacity))
            .or_default()
            .push(block);
        evicted
    }

    fn drain_all(&mut self) -> Vec<CachedBlock> {
        let mut drained = Vec::with_capacity(self.total_blocks);
        for (_, mut list) in std::mem::take(&mut self.by_stream_size) {
            drained.append(&mut list);
        }
        self.total_bytes = 0;
        self.total_blocks = 0;
        drained
    }
}

struct Slab {
    handle: Handle,
    address: u64,
    pin: Option<MemoryResourcePin>,
    reservation: Arc<SlabReservation>,
    next: usize,
    capacity: usize,
    device: usize,
    stream: u64,
}

thread_local! {
    static SMALL: RefCell<Vec<Slab>> = const { RefCell::new(Vec::new()) };
    static MEDIUM: RefCell<Vec<Slab>> = const { RefCell::new(Vec::new()) };
}

fn ledgers() -> &'static [DeviceMemoryLedger] {
    static LEDGERS: OnceLock<Vec<DeviceMemoryLedger>> = OnceLock::new();
    LEDGERS.get_or_init(|| {
        (0..device_count())
            .map(|_| DeviceMemoryLedger::default())
            .collect()
    })
}

fn pools() -> &'static [Mutex<DeviceBlockPool>] {
    static POOLS: OnceLock<Vec<Mutex<DeviceBlockPool>>> = OnceLock::new();
    POOLS.get_or_init(|| {
        (0..device_count())
            .map(|_| Mutex::new(DeviceBlockPool::default()))
            .collect()
    })
}

pub(super) fn ledger(device: usize) -> &'static DeviceMemoryLedger {
    &ledgers()[device]
}

fn bucket_size(physical: usize) -> usize {
    let step = if physical <= 16 * 1024 * 1024 {
        2 * 1024 * 1024
    } else if physical <= 64 * 1024 * 1024 {
        4 * 1024 * 1024
    } else {
        16 * 1024 * 1024
    };
    physical.div_ceil(step) * step
}

fn raw_alloc_with_retry(
    c: &ComputeClient<CudaRuntime>,
    device: usize,
    bytes: usize,
) -> (Handle, u64, Option<MemoryResourcePin>) {
    match c.try_empty_with_resource(bytes) {
        Ok((handle, resource)) => {
            let (ptr, pin) = crate::backend_runtime::extract_resource_address(&resource);
            (handle, ptr, pin)
        }
        Err(_) => {
            let _ = empty_cache(Some(device));
            let (handle, resource) = c
                .try_empty_with_resource(bytes)
                .expect("RUDA device allocation failed");
            let (ptr, pin) = crate::backend_runtime::extract_resource_address(&resource);
            (handle, ptr, pin)
        }
    }
}

pub(super) fn allocate(bytes: usize) -> (Allocation, u64) {
    let device = current_device_ordinal();
    let stream = streams::current();
    let dev_ledger = ledger(device);
    dev_ledger.alloc_calls.fetch_add(1, Ordering::Relaxed);

    let physical = bytes.max(4);
    if async_dispatch_enabled() && physical <= MEDIUM_BYTES {
        let (pool, capacity) = if physical <= SMALL_BYTES {
            (&SMALL, SLAB_BYTES)
        } else {
            (&MEDIUM, MEDIUM_SLAB_BYTES)
        };
        return pool.with(|slots_cell| {
            let span = physical.div_ceil(ALIGNMENT) * ALIGNMENT;
            let needs_new = {
                let slots = slots_cell.borrow();
                match slots
                    .iter()
                    .position(|s| s.device == device && s.stream == stream)
                {
                    Some(idx) => slots[idx].next + span > slots[idx].capacity,
                    None => true,
                }
            };
            let created = if needs_new {
                let c = client_for(device);
                let (handle, address, pin) = raw_alloc_with_retry(&c, device, capacity);
                dev_ledger.add_reserved(capacity);
                let reservation = Arc::new(SlabReservation { device, capacity });
                Some(Slab {
                    handle,
                    address,
                    pin,
                    reservation,
                    next: 0,
                    capacity,
                    device,
                    stream,
                })
            } else {
                None
            };
            let mut slots = slots_cell.borrow_mut();
            let pos = slots
                .iter()
                .position(|s| s.device == device && s.stream == stream);
            let idx = if let Some(new_slab) = created {
                if let Some(existing) = pos {
                    slots[existing] = new_slab;
                    existing
                } else {
                    slots.push(new_slab);
                    slots.len() - 1
                }
            } else {
                pos.unwrap()
            };
            let slab = &mut slots[idx];
            let start = slab.next;
            slab.next += span;
            // Slices are never recycled in a live slab. Existing native binding
            // lifetimes and address leases retain its backing after rollover.
            let handle = slab
                .handle
                .clone()
                .offset_start(start as u64)
                .offset_end((slab.capacity - start - physical) as u64);
            dev_ledger.add_allocated(bytes);
            (
                Allocation {
                    handle,
                    bytes,
                    device,
                    stream,
                    cross_stream: AtomicBool::new(false),
                    cached_block: None,
                    direct_reserved_bytes: 0,
                    external_deleter: None,
                    _slab_lease: Some(slab.reservation.clone()),
                    _pin: slab.pin.clone(),
                },
                slab.address + start as u64,
            )
        });
    }

    if async_dispatch_enabled() && physical <= MAX_CACHED_BLOCK_BYTES {
        let bucket = bucket_size(physical);
        let cached = {
            let mut guard = pools()[device].lock().expect("RUDA block pool lock");
            guard.take(stream, bucket)
        };
        let block = if let Some(hit) = cached {
            dev_ledger.cache_hits.fetch_add(1, Ordering::Relaxed);
            dev_ledger
                .cached_free_bytes
                .fetch_sub(hit.capacity as u64, Ordering::Relaxed);
            hit
        } else {
            let c = client_for(device);
            let (handle, address, pin) = raw_alloc_with_retry(&c, device, bucket);
            dev_ledger.add_reserved(bucket);
            CachedBlock {
                handle,
                address,
                capacity: bucket,
                pin,
            }
        };
        let handle = if block.capacity > physical {
            block
                .handle
                .clone()
                .offset_end((block.capacity - physical) as u64)
        } else {
            block.handle.clone()
        };
        let address = block.address;
        let pin = block.pin.clone();
        dev_ledger.add_allocated(bytes);
        return (
            Allocation {
                handle,
                bytes,
                device,
                stream,
                cross_stream: AtomicBool::new(false),
                cached_block: Some(block),
                direct_reserved_bytes: 0,
                external_deleter: None,
                _slab_lease: None,
                _pin: pin,
            },
            address,
        );
    }

    let c = client_for(device);
    let (handle, address, pin) = raw_alloc_with_retry(&c, device, physical);
    if !async_dispatch_enabled() {
        sync(&c);
    }
    dev_ledger.add_reserved(physical);
    dev_ledger.add_allocated(bytes);
    (
        Allocation {
            handle,
            bytes,
            device,
            stream,
            cross_stream: AtomicBool::new(false),
            cached_block: None,
            direct_reserved_bytes: physical,
            external_deleter: None,
            _slab_lease: None,
            _pin: pin,
        },
        address,
    )
}

pub(super) unsafe fn import_external(
    ptr: u64,
    bytes: usize,
    device: usize,
    callback: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    context: *mut std::ffi::c_void,
) -> Allocation {
    let c = client_for(device);
    let stream = streams::current_for(device);
    let handle = unsafe { crate::backend_runtime::import_external_handle(&c, ptr, bytes) }
        .unwrap_or_else(|e| panic!("{e}"));
    Allocation {
        handle,
        bytes,
        device,
        stream,
        cross_stream: AtomicBool::new(false),
        cached_block: None,
        direct_reserved_bytes: 0,
        external_deleter: Some(ExternalDeleter {
            callback,
            context: context as usize,
        }),
        _slab_lease: None,
        _pin: None,
    }
}

impl Allocation {
    pub(super) fn mark_cross_stream(&self, target_stream: u64) {
        if target_stream != self.stream {
            self.cross_stream.store(true, Ordering::Relaxed);
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(ext) = self.external_deleter.take() {
            if async_dispatch_enabled() {
                streams::device_sync_for(self.device);
            }
            if let Some(cb) = ext.callback {
                unsafe { cb(ext.context as *mut std::ffi::c_void) };
            }
            return;
        }
        let dev_ledger = ledger(self.device);
        dev_ledger.sub_allocated(self.bytes);
        if let Some(block) = self.cached_block.take() {
            if async_dispatch_enabled() && !self.cross_stream.load(Ordering::Relaxed) {
                let cap = block.capacity;
                let evicted = {
                    let mut guard = pools()[self.device].lock().expect("RUDA block pool lock");
                    guard.insert(self.stream, block)
                };
                dev_ledger
                    .cached_free_bytes
                    .fetch_add(cap as u64, Ordering::Relaxed);
                if !evicted.is_empty() {
                    let evicted_bytes: usize = evicted.iter().map(|b| b.capacity).sum();
                    dev_ledger
                        .cached_free_bytes
                        .fetch_sub(evicted_bytes as u64, Ordering::Relaxed);
                    dev_ledger.sub_reserved(evicted_bytes);
                }
            } else {
                dev_ledger.sub_reserved(block.capacity);
            }
        }
        if self.direct_reserved_bytes > 0 {
            dev_ledger.sub_reserved(self.direct_reserved_bytes);
        }
    }
}

pub(super) fn empty_cache(device_filter: Option<usize>) -> u64 {
    SMALL.with(|slots| {
        slots
            .borrow_mut()
            .retain(|s| device_filter.is_some_and(|d| s.device != d));
    });
    MEDIUM.with(|slots| {
        slots
            .borrow_mut()
            .retain(|s| device_filter.is_some_and(|d| s.device != d));
    });

    let range = match device_filter {
        Some(d) => d..d + 1,
        None => 0..device_count(),
    };
    let mut released_total = 0u64;
    for dev in range {
        streams::device_sync_for(dev);
        let drained = {
            let mut guard = pools()[dev].lock().expect("RUDA block pool lock");
            guard.drain_all()
        };
        if !drained.is_empty() {
            let bytes: usize = drained.iter().map(|b| b.capacity).sum();
            let dev_ledger = ledger(dev);
            dev_ledger
                .cached_free_bytes
                .fetch_sub(bytes as u64, Ordering::Relaxed);
            dev_ledger.sub_reserved(bytes);
            released_total += bytes as u64;
        }
        drop(drained);
        let c = client_for(dev);
        c.memory_cleanup();
        sync(&c);
    }
    released_total
}

pub(super) fn reset_peak_stats(device: usize) {
    ledger(device).reset_peaks();
}

pub(super) fn memory_stat(device: usize, kind: u64) -> u64 {
    let dev_ledger = ledger(device);
    match kind {
        0 => dev_ledger.allocated_current.load(Ordering::Relaxed),
        1 => dev_ledger.allocated_peak.load(Ordering::Relaxed),
        2 => dev_ledger.reserved_current.load(Ordering::Relaxed),
        3 => dev_ledger.reserved_peak.load(Ordering::Relaxed),
        4 => dev_ledger.alloc_calls.load(Ordering::Relaxed),
        5 => dev_ledger.cache_hits.load(Ordering::Relaxed),
        6 => dev_ledger.cached_free_bytes.load(Ordering::Relaxed),
        _ => 0,
    }
}
