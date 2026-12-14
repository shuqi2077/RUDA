//! Zero-host-staging native device collectives over [`RudaTensor`] and runtime [`ServerCommunication`].

use alloc::vec::Vec;
use ruda_core::tensor::collective::CollectiveShape;
use ruda_kernel::{
    dsl::server::ReduceOperation,
    tensor::{RudaTensor, allocation::empty_device_contiguous_dtype, contiguous::into_contiguous},
};
use ruda_tensor::{DeviceId, Shape, TensorMetadata};

use crate::DeviceRuntime;

/// Whether `device` has a native GPU-to-GPU collective transport (such as NCCL on CUDA).
pub fn has_native_transport<R: DeviceRuntime>(device: &R::Device) -> bool {
    R::client(device).has_device_transport()
}

/// Device ID associated with `device` in the runtime's collective group ordering.
pub fn runtime_device_id<R: DeviceRuntime>(device: &R::Device) -> DeviceId {
    R::client(device).device_id()
}

/// Wait on the device's collective communication stream and join it to the compute stream.
pub fn sync_native_collective<R: DeviceRuntime>(device: &R::Device) {
    R::client(device).sync_collective();
}

/// Native GPU-side `all_reduce` without host staging. Preserves copy-on-write on shared handles.
pub fn native_all_reduce<R: DeviceRuntime>(
    tensor: RudaTensor<R>,
    sum: bool,
    device_ids: Vec<DeviceId>,
) -> Result<RudaTensor<R>, &'static str> {
    let mut client = R::client(&tensor.device);
    if !client.has_device_transport() {
        return Err("runtime has no native inter-device collective transport");
    }
    let contig = into_contiguous(tensor);
    let out = empty_device_contiguous_dtype(
        contig.client.clone(),
        contig.device.clone(),
        contig.shape(),
        contig.dtype,
    );
    let op = if sum {
        ReduceOperation::Sum
    } else {
        ReduceOperation::Mean
    };
    client.all_reduce(
        contig.handle,
        out.handle.clone(),
        out.dtype.into(),
        device_ids,
        op,
    );
    Ok(out)
}

/// Native GPU-side `all_gather` along axis zero in sorted `device_ids` rank order.
pub fn native_all_gather<R: DeviceRuntime>(
    tensor: RudaTensor<R>,
    device_ids: Vec<DeviceId>,
) -> Result<RudaTensor<R>, &'static str> {
    let mut client = R::client(&tensor.device);
    if !client.has_device_transport() {
        return Err("runtime has no native inter-device collective transport");
    }
    let plan = CollectiveShape::all_gather(tensor.shape(), device_ids.len())
        .map_err(|_| "invalid all_gather tensor shape or world size")?;
    let contig = into_contiguous(tensor);
    let out = empty_device_contiguous_dtype(
        contig.client.clone(),
        contig.device.clone(),
        plan.output,
        contig.dtype,
    );
    client.all_gather(
        contig.handle,
        out.handle.clone(),
        out.dtype.into(),
        device_ids,
    );
    Ok(out)
}

/// Native GPU-side `reduce_scatter` along axis zero in sorted `device_ids` rank order.
pub fn native_reduce_scatter<R: DeviceRuntime>(
    tensor: RudaTensor<R>,
    sum: bool,
    device_ids: Vec<DeviceId>,
) -> Result<RudaTensor<R>, &'static str> {
    let mut client = R::client(&tensor.device);
    if !client.has_device_transport() {
        return Err("runtime has no native inter-device collective transport");
    }
    let plan = CollectiveShape::reduce_scatter(tensor.shape(), device_ids.len())
        .map_err(|_| "invalid reduce_scatter tensor shape or world size")?;
    let contig = into_contiguous(tensor);
    let out = empty_device_contiguous_dtype(
        contig.client.clone(),
        contig.device.clone(),
        plan.output,
        contig.dtype,
    );
    let op = if sum {
        ReduceOperation::Sum
    } else {
        ReduceOperation::Mean
    };
    client.reduce_scatter(
        contig.handle,
        out.handle.clone(),
        out.dtype.into(),
        device_ids,
        op,
    );
    Ok(out)
}

/// Native GPU-side `broadcast` from `root` across `device_ids`.
pub fn native_broadcast<R: DeviceRuntime>(
    tensor: RudaTensor<R>,
    root: DeviceId,
    device_ids: Vec<DeviceId>,
) -> Result<RudaTensor<R>, &'static str> {
    let mut client = R::client(&tensor.device);
    if !client.has_device_transport() {
        return Err("runtime has no native inter-device collective transport");
    }
    let shape: Shape = tensor.shape();
    let contig = into_contiguous(tensor);
    let out = empty_device_contiguous_dtype(
        contig.client.clone(),
        contig.device.clone(),
        shape,
        contig.dtype,
    );
    client.broadcast(
        contig.handle,
        out.handle.clone(),
        out.dtype.into(),
        root,
        device_ids,
    );
    Ok(out)
}
