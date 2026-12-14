use std::{collections::HashMap, sync::OnceLock};

use ruda::runtime::server::ServerError;
use ruda_core::backtrace::BackTrace;
use ruda_kernel::dsl::{
    device::DeviceId,
    ir::ElemType,
    server::{CommunicationId, ReduceOperation},
    stub::Mutex,
};

/// Global state map from [`CommunicationId`] to boxed [`cudarc::nccl::sys::ncclUniqueId`].
static UNIQUE_IDS_MAP: OnceLock<Mutex<HashMap<CommunicationId, cudarc::nccl::sys::ncclUniqueId>>> =
    OnceLock::new();

pub(crate) fn get_nccl_comm_id(
    device_ids: Vec<DeviceId>,
) -> Result<cudarc::nccl::sys::ncclUniqueId, ServerError> {
    let mut unique_ids_map = UNIQUE_IDS_MAP
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| ServerError::Generic {
            reason: "NCCL communicator ID registry lock is poisoned".into(),
            backtrace: BackTrace::capture(),
        })?;
    let comm_id = CommunicationId::from(device_ids);
    match unique_ids_map.get(&comm_id) {
        Some(id) => Ok(*id),
        None => {
            let id = cudarc::nccl::result::get_uniqueid().map_err(|e| ServerError::Generic {
                reason: format!("NCCL get_uniqueid failed: {e:?}"),
                backtrace: BackTrace::capture(),
            })?;
            unique_ids_map.insert(comm_id, id);
            Ok(id)
        }
    }
}

pub(crate) fn to_nccl_op(op: ReduceOperation) -> cudarc::nccl::sys::ncclRedOp_t {
    match op {
        ReduceOperation::Sum => cudarc::nccl::sys::ncclRedOp_t::ncclSum,
        ReduceOperation::Mean => cudarc::nccl::sys::ncclRedOp_t::ncclAvg,
    }
}

/// Map a Ruda [`ElemType`] and buffer byte size to `(ncclDataType_t, element_count)`.
///
/// When `allow_raw_bytes` is `true` (non-arithmetic byte-preserving transfers such as
/// `all_gather`, `broadcast`, `send`, and `recv`), types without a dedicated NCCL arithmetic
/// reduction format (`Bool`, `I16`, `U16`, `TF32`, `Flex32`, minifloats) are transferred
/// losslessly as `ncclUint8` byte streams instead of panicking. When `allow_raw_bytes` is `false`
/// (arithmetic reductions), unsupported types return a structured [`ServerError`].
pub(crate) fn try_nccl_dtype_count(
    dtype: ElemType,
    size: u64,
    allow_raw_bytes: bool,
) -> Result<(cudarc::nccl::sys::ncclDataType_t, usize), ServerError> {
    let unsupported = |label: &str| -> Result<(cudarc::nccl::sys::ncclDataType_t, usize), ServerError> {
        if allow_raw_bytes {
            Ok((cudarc::nccl::sys::ncclDataType_t::ncclUint8, size as usize))
        } else {
            Err(ServerError::Generic {
                reason: format!("NCCL arithmetic reduction does not support {label} ({dtype:?})"),
                backtrace: BackTrace::capture(),
            })
        }
    };

    match dtype {
        ElemType::Float(
            ruda_kernel::dsl::ir::FloatKind::E2M1
            | ruda_kernel::dsl::ir::FloatKind::E2M3
            | ruda_kernel::dsl::ir::FloatKind::E3M2
            | ruda_kernel::dsl::ir::FloatKind::UE8M0,
        ) => unsupported("minifloat"),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::E4M3) => Ok((
            cudarc::nccl::sys::ncclDataType_t::ncclFloat8e4m3,
            size as usize,
        )),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::E5M2) => Ok((
            cudarc::nccl::sys::ncclDataType_t::ncclFloat8e5m2,
            size as usize,
        )),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::F16) => Ok((
            cudarc::nccl::sys::ncclDataType_t::ncclFloat16,
            (size / 2) as usize,
        )),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::BF16) => Ok((
            cudarc::nccl::sys::ncclDataType_t::ncclBfloat16,
            (size / 2) as usize,
        )),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::Flex32) => unsupported("Flex32"),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::F32) => Ok((
            cudarc::nccl::sys::ncclDataType_t::ncclFloat32,
            (size / 4) as usize,
        )),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::TF32) => unsupported("TF32"),
        ElemType::Float(ruda_kernel::dsl::ir::FloatKind::F64) => Ok((
            cudarc::nccl::sys::ncclDataType_t::ncclFloat64,
            (size / 8) as usize,
        )),
        ElemType::Int(int_kind) => match int_kind {
            ruda_kernel::dsl::ir::IntKind::I8 => Ok((
                cudarc::nccl::sys::ncclDataType_t::ncclInt8,
                size as usize,
            )),
            ruda_kernel::dsl::ir::IntKind::I16 => unsupported("Int16"),
            ruda_kernel::dsl::ir::IntKind::I32 => Ok((
                cudarc::nccl::sys::ncclDataType_t::ncclInt32,
                (size / 4) as usize,
            )),
            ruda_kernel::dsl::ir::IntKind::I64 => Ok((
                cudarc::nccl::sys::ncclDataType_t::ncclInt64,
                (size / 8) as usize,
            )),
        },
        ElemType::UInt(uint_kind) => match uint_kind {
            ruda_kernel::dsl::ir::UIntKind::U8 => Ok((
                cudarc::nccl::sys::ncclDataType_t::ncclUint8,
                size as usize,
            )),
            ruda_kernel::dsl::ir::UIntKind::U16 => unsupported("UInt16"),
            ruda_kernel::dsl::ir::UIntKind::U32 => Ok((
                cudarc::nccl::sys::ncclDataType_t::ncclUint32,
                (size / 4) as usize,
            )),
            ruda_kernel::dsl::ir::UIntKind::U64 => Ok((
                cudarc::nccl::sys::ncclDataType_t::ncclUint64,
                (size / 8) as usize,
            )),
        },
        ElemType::Bool => unsupported("Bool"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruda_kernel::dsl::ir::{FloatKind, IntKind, UIntKind};

    #[test]
    fn raw_byte_mode_handles_bool_and_16bit_without_panicking() {
        for dtype in [
            ElemType::Bool,
            ElemType::Int(IntKind::I16),
            ElemType::UInt(UIntKind::U16),
            ElemType::Float(FloatKind::TF32),
            ElemType::Float(FloatKind::E2M1),
        ] {
            let (nccl_ty, count) = try_nccl_dtype_count(dtype, 64, true).unwrap();
            assert_eq!(nccl_ty, cudarc::nccl::sys::ncclDataType_t::ncclUint8);
            assert_eq!(count, 64);
            assert!(try_nccl_dtype_count(dtype, 64, false).is_err());
        }
    }
}
