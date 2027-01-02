//! Per-device thread-local stream selection, backed by real RUDA physical streams/events.
use super::*;
use ruda_core::stream_id::StreamId;
use crate::backend_runtime::interop::{self, StreamCommand};

thread_local! {
    static CURRENT: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn current_for(device_ordinal: usize) -> u64 {
    CURRENT.with(|slots| slots.borrow().get(device_ordinal).copied().unwrap_or(0))
}

pub(super) fn current() -> u64 {
    current_for(super::current_device_ordinal())
}

fn set_current_for(device_ordinal: usize, stream: u64) {
    CURRENT.with(|slots| {
        let mut slots = slots.borrow_mut();
        if slots.len() <= device_ordinal {
            slots.resize(device_ordinal + 1, 0);
        }
        slots[device_ordinal] = stream;
    });
}

pub(super) fn bind_for(device_ordinal: usize, client: &mut ComputeClient<CudaRuntime>) {
    // IDs are allocated/validated by the CUDA service and do not alias within
    // its configured pool. Tensor bindings retain their allocation-origin stream.
    unsafe {
        client.set_stream(StreamId {
            value: current_for(device_ordinal),
        });
    }
}

pub(super) fn device_sync_for(device_ordinal: usize) {
    interop::command(
        super::client_for(device_ordinal).device_id(),
        StreamCommand::DeviceSynchronize,
    )
    .expect("RUDA device sync failed");
}

pub(super) fn device_sync() {
    device_sync_for(super::current_device_ordinal());
}

/// Private in-process ABI. All calls return status; errors stay on the caller's
/// thread. `object` is an event ID except for record-allocation (op 12).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_stream(
    op: u32,
    stream: u64,
    object: u64,
    flags: u32,
    result: *mut u64,
) -> i32 {
    checked(|| {
        assert!(!result.is_null());
        let ordinal = super::current_device_ordinal();
        if op == 0 {
            unsafe {
                *result = current_for(ordinal);
            }
            return;
        }
        let device = super::client_for(ordinal).device_id();
        let value = match op {
            1 => interop::command(
                device,
                if flags == 0 {
                    StreamCommand::Create
                } else {
                    StreamCommand::CreatePriority(flags as i32)
                },
            )
            .expect("stream creation failed"),
            2 => {
                let previous = current_for(ordinal);
                if stream != previous {
                    interop::command(device, StreamCommand::Validate(stream))
                        .expect("invalid stream");
                    set_current_for(ordinal, stream);
                }
                previous
            }
            3 => interop::command(device, StreamCommand::Query(stream))
                .expect("stream query failed"),
            4 => interop::command(device, StreamCommand::Synchronize(stream))
                .expect("stream synchronize failed"),
            5 => {
                assert!(flags <= 1);
                interop::command(
                    device,
                    StreamCommand::Record {
                        stream,
                        event: object,
                        timing: flags == 1,
                    },
                )
                .expect("event record failed")
            }
            6 => interop::command(
                device,
                StreamCommand::Wait {
                    stream,
                    event: object,
                },
            )
            .expect("event wait failed"),
            7 => interop::command(device, StreamCommand::EventQuery(object))
                .expect("event query failed"),
            8 => interop::command(device, StreamCommand::EventSynchronize(object))
                .expect("event synchronize failed"),
            9 => interop::command(device, StreamCommand::EventDestroy(object))
                .expect("event destroy failed"),
            10 => interop::command(
                device,
                StreamCommand::Elapsed {
                    start: stream,
                    end: object,
                },
            )
            .expect("event elapsed time failed"),
            11 => {
                device_sync_for(ordinal);
                0
            }
            13 => interop::command(device, StreamCommand::NativeStream(stream))
                .expect("native stream query failed"),
            14 => interop::command(device, StreamCommand::Priority(stream))
                .expect("native stream priority query failed"),
            15 => interop::command(device, StreamCommand::PriorityRange)
                .expect("native stream priority range query failed"),
            12 => {
                let allocation = object as *const Allocation;
                assert!(!allocation.is_null());
                let alloc_ref = unsafe { &*allocation };
                alloc_ref.mark_cross_stream(stream);
                let alloc_dev = super::client_for(alloc_ref.device).device_id();
                interop::record_allocation(alloc_dev, stream, alloc_ref.handle.clone())
                    .expect("record_stream allocation retention failed");
                0
            }
            _ => panic!("unknown RUDA stream command"),
        };
        unsafe {
            *result = value;
        }
    })
}
