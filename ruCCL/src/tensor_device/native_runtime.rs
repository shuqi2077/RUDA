//! Zero-host-staging native GPU collective communicator for [`DeviceBackend`].
//!
//! Uses the runtime's native device transport (such as NCCL / GPU P2P streams on CUDA) directly on
//! [`RudaTensor`] allocations without copying tensors through host memory.

use super::TensorDeviceError;
use crate::ReduceOperation;
use ruda_tensor::{
    DeviceId,
    collective::{
        BroadcastTensorCollective, IntegerTensorCollective, ReplicatedTensorCollective,
        TensorCollective,
    },
};
use ruda_tensor_device::{
    BoolElement, DeviceBackend, DeviceRuntime, FloatElement, IntElement, RudaTensor,
    native_collective::{
        has_native_transport, native_all_gather, native_all_reduce, native_broadcast,
        native_reduce_scatter, runtime_device_id, sync_native_collective,
    },
};

/// Same-process native GPU collective handle for one local rank in a sorted multi-GPU group.
#[derive(Clone, Debug)]
pub struct NativeDeviceCommunicator<R: DeviceRuntime> {
    device: R::Device,
    device_ids: Vec<DeviceId>,
    rank: u32,
}

impl<R: DeviceRuntime> NativeDeviceCommunicator<R> {
    /// Construct a native GPU communicator for `local_device` within `group_devices`.
    ///
    /// Ranks are ordered deterministically by their sorted runtime [`DeviceId`]s so they match the
    /// underlying NCCL / device-server rank assignment.
    pub fn new(local_device: R::Device, group_devices: &[R::Device]) -> Result<Self, TensorDeviceError> {
        if group_devices.is_empty() {
            return Err(TensorDeviceError::InvalidBuffer(
                "native device collective group cannot be empty",
            ));
        }
        if !has_native_transport::<R>(&local_device) {
            return Err(TensorDeviceError::Data(
                "selected device runtime does not expose a native GPU collective transport".into(),
            ));
        }
        let mut device_ids: Vec<DeviceId> = group_devices
            .iter()
            .map(runtime_device_id::<R>)
            .collect();
        device_ids.sort();
        device_ids.dedup();
        if device_ids.len() != group_devices.len() {
            return Err(TensorDeviceError::InvalidBuffer(
                "native device collective group contains duplicate devices",
            ));
        }
        let local_id = runtime_device_id::<R>(&local_device);
        let rank = device_ids
            .iter()
            .position(|id| *id == local_id)
            .ok_or(TensorDeviceError::DeviceMismatch)? as u32;
        Ok(Self {
            device: local_device,
            device_ids,
            rank,
        })
    }

    pub fn device(&self) -> &R::Device {
        &self.device
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn world_size(&self) -> u32 {
        self.device_ids.len() as u32
    }

    /// Join queued collective stream work back onto this rank's compute stream.
    pub fn sync_collective(&self) {
        sync_native_collective::<R>(&self.device);
    }

    pub fn all_reduce(
        &self,
        tensor: RudaTensor<R>,
        op: ReduceOperation,
    ) -> Result<RudaTensor<R>, TensorDeviceError> {
        if tensor.device != self.device {
            return Err(TensorDeviceError::DeviceMismatch);
        }
        let out = native_all_reduce(tensor, op == ReduceOperation::Sum, self.device_ids.clone())
            .map_err(|e| TensorDeviceError::Data(e.into()))?;
        self.sync_collective();
        Ok(out)
    }

    pub fn all_gather(&self, tensor: RudaTensor<R>) -> Result<RudaTensor<R>, TensorDeviceError> {
        if tensor.device != self.device {
            return Err(TensorDeviceError::DeviceMismatch);
        }
        let out = native_all_gather(tensor, self.device_ids.clone())
            .map_err(|e| TensorDeviceError::Data(e.into()))?;
        self.sync_collective();
        Ok(out)
    }

    pub fn reduce_scatter(
        &self,
        tensor: RudaTensor<R>,
        op: ReduceOperation,
    ) -> Result<RudaTensor<R>, TensorDeviceError> {
        if tensor.device != self.device {
            return Err(TensorDeviceError::DeviceMismatch);
        }
        let out =
            native_reduce_scatter(tensor, op == ReduceOperation::Sum, self.device_ids.clone())
                .map_err(|e| TensorDeviceError::Data(e.into()))?;
        self.sync_collective();
        Ok(out)
    }

    pub fn broadcast(
        &self,
        tensor: RudaTensor<R>,
        root: u32,
    ) -> Result<RudaTensor<R>, TensorDeviceError> {
        if tensor.device != self.device {
            return Err(TensorDeviceError::DeviceMismatch);
        }
        let root_id = *self
            .device_ids
            .get(root as usize)
            .ok_or(TensorDeviceError::InvalidBuffer("broadcast root rank out of range"))?;
        let out = native_broadcast(tensor, root_id, self.device_ids.clone())
            .map_err(|e| TensorDeviceError::Data(e.into()))?;
        self.sync_collective();
        Ok(out)
    }
}

impl<R, F, I, BT> TensorCollective<DeviceBackend<R, F, I, BT>> for NativeDeviceCommunicator<R>
where
    R: DeviceRuntime,
    F: FloatElement,
    I: IntElement,
    BT: BoolElement,
{
    type Error = TensorDeviceError;

    fn world_size(&self) -> u32 {
        NativeDeviceCommunicator::world_size(self)
    }

    fn all_gather_float(&self, value: RudaTensor<R>) -> Result<RudaTensor<R>, Self::Error> {
        self.all_gather(value)
    }

    fn reduce_scatter_sum(&self, value: RudaTensor<R>) -> Result<RudaTensor<R>, Self::Error> {
        self.reduce_scatter(value, ReduceOperation::Sum)
    }
}

impl<R, F, I, BT> ReplicatedTensorCollective<DeviceBackend<R, F, I, BT>>
    for NativeDeviceCommunicator<R>
where
    R: DeviceRuntime,
    F: FloatElement,
    I: IntElement,
    BT: BoolElement,
{
    fn all_reduce_sum(&self, value: RudaTensor<R>) -> Result<RudaTensor<R>, Self::Error> {
        self.all_reduce(value, ReduceOperation::Sum)
    }
}

impl<R, F, I, BT> BroadcastTensorCollective<DeviceBackend<R, F, I, BT>>
    for NativeDeviceCommunicator<R>
where
    R: DeviceRuntime,
    F: FloatElement,
    I: IntElement,
    BT: BoolElement,
{
    fn rank(&self) -> u32 {
        NativeDeviceCommunicator::rank(self)
    }

    fn broadcast_float(
        &self,
        value: RudaTensor<R>,
        root: u32,
    ) -> Result<RudaTensor<R>, Self::Error> {
        self.broadcast(value, root)
    }
}

impl<R, F, I, BT> IntegerTensorCollective<DeviceBackend<R, F, I, BT>>
    for NativeDeviceCommunicator<R>
where
    R: DeviceRuntime,
    F: FloatElement,
    I: IntElement,
    BT: BoolElement,
{
    fn all_gather_int(&self, value: RudaTensor<R>) -> Result<RudaTensor<R>, Self::Error> {
        self.all_gather(value)
    }
}
