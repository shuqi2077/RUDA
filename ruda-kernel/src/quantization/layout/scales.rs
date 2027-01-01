use alloc::{format, string::String};
use crate::library::{
    FastDivmod,
    tensor::{
        View,
        layout::{Coords1d, Layout, LayoutExpand},
    },
};
use crate::dsl::{
    ir::{ElemType, FloatKind},
    prelude::*,
};
use crate::library::{tensor::launch::ViewArg};

use crate::quantization::scheme::{QuantLevel, QuantScheme, QuantStore};
use ruda_core::{backtrace::BackTrace, tensor::Shape};

/// Layout for quantization scales, indexed by quant element index and returns the corresponding
/// scale based on the quantization type.
#[derive(RudaType, RudaLaunch)]
pub enum ScalesLayout {
    PerTensor(PerTensorLayout),
    BlockScaled(BlockScaledLayout),
}

#[ruda]
impl Layout for ScalesLayout {
    type Coordinates = Coords1d;
    type SourceCoordinates = Coords1d;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        match self {
            ScalesLayout::PerTensor(layout) => layout.to_source_pos(pos),
            ScalesLayout::BlockScaled(layout) => layout.to_source_pos(pos),
        }
    }

    fn shape(&self) -> Self::Coordinates {
        match self {
            ScalesLayout::PerTensor(layout) => layout.shape(),
            ScalesLayout::BlockScaled(layout) => layout.shape(),
        }
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        match self {
            ScalesLayout::PerTensor(layout) => layout.is_in_bounds(pos),
            ScalesLayout::BlockScaled(layout) => layout.is_in_bounds(pos),
        }
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        match self {
            ScalesLayout::PerTensor(layout) => layout.to_source_pos_checked(pos),
            ScalesLayout::BlockScaled(layout) => layout.to_source_pos_checked(pos),
        }
    }
}

#[ruda]
impl ScalesLayout {
    /// Whether the position is at the start of a new block. Used for electing a unit to write each
    /// scale.
    pub fn is_block_start(&self, pos: usize) -> bool {
        match self {
            ScalesLayout::PerTensor(layout) => layout.is_block_start(pos),
            ScalesLayout::BlockScaled(layout) => layout.is_block_start(pos),
        }
    }
}

#[derive(RudaType, RudaLaunch)]
pub struct PerTensorLayout {
    tensor_len: usize,
}

#[ruda]
impl PerTensorLayout {
    pub fn new(tensor_len: usize) -> Self {
        PerTensorLayout { tensor_len }
    }
}

#[ruda]
impl Layout for PerTensorLayout {
    type Coordinates = Coords1d;
    type SourceCoordinates = Coords1d;

    fn to_source_pos(&self, _pos: Self::Coordinates) -> Self::SourceCoordinates {
        0usize.runtime()
    }

    fn shape(&self) -> Self::Coordinates {
        self.tensor_len
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        pos < self.tensor_len
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        (self.to_source_pos(pos), self.is_in_bounds(pos))
    }
}

#[ruda]
impl PerTensorLayout {
    /// Whether the position is at the start of a new block. Used for electing a unit to write each
    /// scale.
    pub fn is_block_start(&self, pos: usize) -> bool {
        pos == 0
    }
}

#[derive(RudaType, RudaLaunch)]
pub struct BlockScaledLayout {
    tensor_shape: Sequence<FastDivmod<usize>>,
    tensor_len: usize,
    scales_strides: Sequence<usize>,
    #[ruda(comptime)]
    block_size: Vec<u8>,
    #[ruda(comptime)]
    scales_vector_size: usize,
}

#[ruda]
impl BlockScaledLayout {
    pub fn new(
        tensor_shape: Sequence<FastDivmod<usize>>,
        tensor_len: usize,
        scales_strides: Sequence<usize>,
        #[comptime] block_size: Vec<u8>,
        #[comptime] scales_vector_size: usize,
    ) -> Self {
        BlockScaledLayout {
            tensor_shape,
            tensor_len,
            scales_strides,
            block_size,
            scales_vector_size,
        }
    }
}

#[ruda]
impl Layout for BlockScaledLayout {
    type Coordinates = Coords1d;
    type SourceCoordinates = Coords1d;

    fn to_source_pos(&self, pos: Self::Coordinates) -> Self::SourceCoordinates {
        let rank = self.scales_strides.len().comptime();
        let mut offs = pos;
        let mut scale_offs = 0;

        #[unroll]
        for i in 0..rank {
            let dim = rank - i - 1;
            let block_size_local = comptime![self.block_size[dim] as usize];
            let (rem, offs_local) = self.tensor_shape[dim].div_mod(offs);

            offs = rem;
            scale_offs += (offs_local / block_size_local) * self.scales_strides[dim];
        }

        scale_offs / self.scales_vector_size
    }

    fn shape(&self) -> Self::Coordinates {
        self.tensor_len
    }

    fn is_in_bounds(&self, pos: Self::Coordinates) -> bool {
        pos < self.tensor_len
    }

    fn to_source_pos_checked(&self, pos: Self::Coordinates) -> (Self::SourceCoordinates, bool) {
        (self.to_source_pos(pos), self.is_in_bounds(pos))
    }
}

#[ruda]
impl BlockScaledLayout {
    /// Whether the position is at the start of a new block. Used for electing a unit to write each
    /// scale.
    pub fn is_block_start(&self, pos: usize) -> bool {
        let rank = self.scales_strides.len().comptime();
        let mut offs = pos;
        let mut is_start = true;

        #[unroll]
        for i in 0..rank {
            let dim = rank - i - 1;
            let block_size_local = comptime![self.block_size[dim] as usize];
            let (rem, offs_local) = self.tensor_shape[dim].div_mod(offs);
            offs = rem;
            is_start &= offs_local.is_multiple_of(block_size_local);
        }

        is_start
    }
}

/// TensorView with a linear layout inferred from the shape/strides at launch.
/// Useful for elementwise kernels.
pub type ScalesView<E, IO = ReadOnly> = View<E, Coords1d, IO>;
/// Launch type for LinearTensorView.
pub type ScalesViewLaunch<R> = ViewArg<Coords1d, R>;

#[allow(clippy::result_large_err)]
pub(crate) fn invalid_quant_launch(reason: impl Into<String>) -> LaunchError {
    LaunchError::Unknown {
        reason: reason.into(),
        backtrace: BackTrace::capture(),
    }
}

#[allow(clippy::result_large_err)]
pub(crate) fn validate_float_elem_type(elem: ElemType) -> Result<(), LaunchError> {
    match elem {
        ElemType::Float(
            FloatKind::F16
            | FloatKind::BF16
            | FloatKind::Flex32
            | FloatKind::F32
            | FloatKind::TF32
            | FloatKind::F64,
        ) => Ok(()),
        _ => Err(invalid_quant_launch(format!(
            "Unsupported floating-point element type {elem:?}"
        ))),
    }
}

#[allow(clippy::result_large_err)]
pub(crate) fn validate_float_storage_type(ty: StorageType) -> Result<ElemType, LaunchError> {
    match ty {
        StorageType::Scalar(elem) => {
            validate_float_elem_type(elem)?;
            Ok(elem)
        }
        _ => Err(invalid_quant_launch(format!(
            "Unsupported floating-point storage type {ty:?}"
        ))),
    }
}

#[allow(clippy::result_large_err)]
pub(crate) fn validate_numeric_elem_type(elem: ElemType) -> Result<(), LaunchError> {
    if matches!(elem, ElemType::Bool) || elem.size() == 0 {
        return Err(invalid_quant_launch(format!(
            "Unsupported numeric scale element type {elem:?}"
        )));
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
pub(crate) fn expected_quant_values_shape(
    logical_shape: &Shape,
    scheme: &QuantScheme,
) -> Result<(Shape, Option<usize>), LaunchError> {
    if logical_shape.is_empty() {
        return Err(invalid_quant_launch(
            "Quantized tensor shape must have at least one dimension",
        ));
    }
    let _ = logical_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid_quant_launch("Logical tensor shape overflows usize"))?;
    match scheme.store {
        QuantStore::Native => Ok((logical_shape.clone(), None)),
        QuantStore::PackedU32(packed_dim) | QuantStore::PackedNative(packed_dim) => {
            if packed_dim >= logical_shape.len() {
                return Err(invalid_quant_launch(
                    "Quantization packing dimension exceeds tensor rank",
                ));
            }
            let packed_axis = logical_shape.len() - 1 - packed_dim;
            let mut expected = logical_shape.clone();
            expected[packed_axis] = expected[packed_axis].div_ceil(scheme.num_quants());
            Ok((expected, Some(packed_axis)))
        }
    }
}

#[allow(clippy::result_large_err)]
pub(crate) fn validate_scales_binding<R: LaunchMarker>(
    logical_shape: &Shape,
    scales: &TensorBinding<R>,
    scales_vector_size: usize,
    quant_scheme: &QuantScheme,
    scale_elem_size: usize,
    writable: bool,
) -> Result<usize, LaunchError> {
    if scales_vector_size == 0 {
        return Err(invalid_quant_launch("Scales vector size must be non-zero"));
    }
    let span = if writable {
        scales.validate_writable_in_bounds(scale_elem_size)?
    } else {
        scales.validate_in_bounds(scale_elem_size)?
    };
    let vec_bytes = scale_elem_size
        .checked_mul(scales_vector_size)
        .ok_or_else(|| invalid_quant_launch("Scales vector byte size overflows usize"))?;
    if !scales
        .handle
        .offset_start
        .unwrap_or(0)
        .is_multiple_of(vec_bytes as u64)
    {
        return Err(invalid_quant_launch(
            "Scales binding offset is not aligned to vector size",
        ));
    }
    let logical_elems = logical_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| invalid_quant_launch("Logical tensor shape overflows usize"))?;

    match &quant_scheme.level {
        QuantLevel::Tensor => {
            if logical_elems > 0 && span < scales_vector_size {
                return Err(invalid_quant_launch(
                    "Per-tensor scales binding must contain at least one scale element",
                ));
            }
        }
        QuantLevel::Block(block_size) => {
            if scales.shape.len() != logical_shape.len() {
                return Err(invalid_quant_launch(
                    "Block-scaled scales rank must match logical tensor rank",
                ));
            }
            let block_dims = block_size.to_dim_vec(logical_shape.len());
            if block_dims.contains(&0) {
                return Err(invalid_quant_launch(
                    "Quantization block dimensions must be non-zero",
                ));
            }
            if logical_elems > 0 {
                for (&dim_len, (&scale_dim, &block_dim)) in logical_shape
                    .iter()
                    .zip(scales.shape.iter().zip(block_dims.iter()))
                {
                    let required = dim_len.div_ceil(block_dim as usize);
                    if scale_dim < required {
                        return Err(invalid_quant_launch(format!(
                            "Block-scaled scales dimension ({scale_dim}) is smaller than required blocks ({required})"
                        )));
                    }
                }
            }
        }
    }

    if span == 0 {
        return Ok(0);
    }
    let vec_count = ((span - 1) / scales_vector_size)
        .checked_add(1)
        .ok_or_else(|| invalid_quant_launch("Scales vector count overflows usize"))?;
    let array_len = vec_count
        .checked_mul(scales_vector_size)
        .ok_or_else(|| invalid_quant_launch("Scales array length overflows usize"))?;
    let required_bytes = (array_len as u64)
        .checked_mul(scale_elem_size as u64)
        .ok_or_else(|| invalid_quant_launch("Scales byte span overflows u64"))?;
    if required_bytes > scales.handle.size_in_used() {
        return Err(invalid_quant_launch(
            "Scales vector span exceeds backing allocation",
        ));
    }
    Ok(array_len)
}

#[allow(clippy::result_large_err)]
pub(crate) fn try_scales_view_with_shape<R: Runtime>(
    logical_shape: &Shape,
    scales: TensorBinding<R>,
    scales_vector_size: usize,
    quant_scheme: &QuantScheme,
    scale_elem_size: usize,
    writable: bool,
) -> Result<ScalesViewLaunch<R>, LaunchError> {
    let len = validate_scales_binding(
        logical_shape,
        &scales,
        scales_vector_size,
        quant_scheme,
        scale_elem_size,
        writable,
    )?;
    let layout = scales_layout_with_shape(logical_shape, &scales, scales_vector_size, quant_scheme);
    let buffer = unsafe { ArrayArg::from_raw_parts_binding(scales.handle, len) };
    Ok(ScalesViewLaunch::new_array::<ScalesLayout>(buffer, layout))
}

/// Create a scales view from the values and scales handle, vector size and quantization scheme.
/// `values` should be *the quantized tensor*, and will be adjusted by `num_quants`.
pub fn scales_view<R: Runtime>(
    values: TensorBinding<R>,
    scales: TensorBinding<R>,
    scales_vector_size: usize,
    quant_scheme: &QuantScheme,
) -> ScalesViewLaunch<R> {
    let shape =
        try_unpacked_shape(&values.shape, quant_scheme).expect("Invalid quantized values shape");
    scales_view_with_shape(&shape, scales, scales_vector_size, quant_scheme)
}

/// Create a scales view indexed by the exact logical, unpadded tensor shape.
pub fn scales_view_with_shape<R: Runtime>(
    logical_shape: &Shape,
    scales: TensorBinding<R>,
    scales_vector_size: usize,
    quant_scheme: &QuantScheme,
) -> ScalesViewLaunch<R> {
    let scale_elem_size = ElemType::from_quant_param(quant_scheme.param).size();
    try_scales_view_with_shape(
        logical_shape,
        scales,
        scales_vector_size,
        quant_scheme,
        scale_elem_size,
        false,
    )
    .expect("Invalid scales TensorBinding for scales_view_with_shape")
}

pub fn scales_layout<R: Runtime>(
    values: &TensorBinding<R>,
    scales: &TensorBinding<R>,
    scales_vector_size: usize,
    scheme: &QuantScheme,
) -> ScalesLayoutArgs<R> {
    let shape = try_unpacked_shape(&values.shape, scheme).expect("Invalid quantized values shape");
    scales_layout_with_shape(&shape, scales, scales_vector_size, scheme)
}

/// Create a scale layout from the exact logical, unpadded tensor shape.
pub fn scales_layout_with_shape<R: Runtime>(
    logical_shape: &Shape,
    scales: &TensorBinding<R>,
    scales_vector_size: usize,
    scheme: &QuantScheme,
) -> ScalesLayoutArgs<R> {
    assert!(scales_vector_size > 0, "Scales vector size must be non-zero");
    assert_eq!(
        scales.shape.len(),
        scales.strides.len(),
        "Scales shape and strides rank mismatch"
    );
    let values_len = logical_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .expect("Logical tensor shape overflows usize");

    match &scheme.level {
        QuantLevel::Tensor => ScalesLayoutArgs::PerTensor(PerTensorLayoutLaunch::new(values_len)),
        QuantLevel::Block(block_size) => {
            assert_eq!(
                scales.strides.len(),
                logical_shape.len(),
                "Block-scaled scales rank must match logical tensor rank"
            );
            let block_dims = block_size.to_dim_vec(logical_shape.len());
            assert!(
                !block_dims.contains(&0),
                "Quantization block dimensions must be non-zero"
            );
            let tensor_shape = shape_divmod(logical_shape);
            let scales_strides = strides_seq(&scales.strides);
            ScalesLayoutArgs::BlockScaled(BlockScaledLayoutLaunch::new(
                tensor_shape,
                values_len,
                scales_strides,
                block_dims,
                scales_vector_size,
            ))
        }
    }
}

#[allow(clippy::result_large_err)]
fn try_unpacked_shape(shape: &Shape, scheme: &QuantScheme) -> Result<Shape, LaunchError> {
    let mut shape = shape.clone();
    if let Some(dim) = scheme.packing_dim() {
        if dim >= shape.len() {
            return Err(invalid_quant_launch(
                "Quantization packing dimension exceeds tensor rank",
            ));
        }
        let axis = shape.len() - dim - 1;
        shape[axis] = shape[axis]
            .checked_mul(scheme.num_quants())
            .ok_or_else(|| invalid_quant_launch("Unpacked tensor shape overflows usize"))?;
    }
    Ok(shape)
}

fn shape_divmod<R: Runtime>(shape: &[usize]) -> SequenceArg<R, FastDivmod<usize>> {
    let mut out_seq = SequenceArg::new();
    for s in shape {
        out_seq.push(*s);
    }
    out_seq
}

fn strides_seq<R: Runtime>(strides: &[usize]) -> SequenceArg<R, usize> {
    let mut out_seq = SequenceArg::new();
    for s in strides {
        out_seq.push(*s);
    }
    out_seq
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod soundness_tests {
    use super::*;
    use ruda::runtime::server::Handle;
    use ruda_core::{
        device::{DeviceId, ServiceId},
        stream_id::StreamId,
    };

    struct DummyService;

    fn make_binding(bytes: u64, shape: &[usize], strides: &[usize]) -> TensorBinding<()> {
        let service = ServiceId::of::<DummyService>(DeviceId::new(0, 0));
        TensorBinding {
            handle: Handle::new(service, StreamId::current(), bytes).binding(),
            strides: strides.into(),
            shape: shape.into(),
            runtime: Default::default(),
        }
    }

    #[test]
    fn rejects_issue3_forged_scales_span() {
        let n = 4096usize;
        let logical_shape = Shape::new([n * 4]);
        let scheme = QuantScheme::default().with_level(QuantLevel::block([2]));
        let forged_scales = make_binding(4, &[n * 2], &[1 << 17]);

        let res = validate_scales_binding(&logical_shape, &forged_scales, 1, &scheme, 4, false);
        assert!(res.is_err());
    }

    #[test]
    fn rejects_undersized_block_scales_even_when_buffer_matches_shape() {
        let logical_shape = Shape::new([16384]);
        let scheme = QuantScheme::default().with_level(QuantLevel::block([2]));
        let one_scale = make_binding(4, &[1], &[1]);

        let res = validate_scales_binding(&logical_shape, &one_scale, 1, &scheme, 4, false);
        assert!(res.is_err());
    }

    #[test]
    fn rejects_zero_block_size_and_rank_mismatch() {
        let logical_shape = Shape::new([16, 16]);
        let zero_block = QuantScheme::default().with_level(QuantLevel::block([0]));
        let scales_2d = make_binding(16 * 16 * 4, &[16, 16], &[16, 1]);
        assert!(
            validate_scales_binding(&logical_shape, &scales_2d, 1, &zero_block, 4, false).is_err()
        );

        let valid_block = QuantScheme::default().with_level(QuantLevel::block([4]));
        let wrong_rank_scales = make_binding(64 * 4, &[64], &[1]);
        assert!(
            validate_scales_binding(&logical_shape, &wrong_rank_scales, 1, &valid_block, 4, false)
                .is_err()
        );
    }

    #[test]
    fn rejects_stride_overflow_misaligned_offsets_and_overlapping_outputs() {
        let overflow = make_binding(64, &[4], &[usize::MAX]);
        assert!(overflow.validate_in_bounds(4).is_err());

        let mut misaligned = make_binding(64, &[4], &[1]);
        misaligned.handle.offset_start = Some(2);
        assert!(misaligned.validate_in_bounds(4).is_err());

        let mut out_of_range = make_binding(16, &[1], &[1]);
        out_of_range.handle.offset_start = Some(20);
        assert!(out_of_range.validate_in_bounds(4).is_err());

        let overlapping = make_binding(64, &[8], &[0]);
        assert!(overlapping.validate_in_bounds(4).is_ok());
        assert!(overlapping.validate_writable_in_bounds(4).is_err());
    }

    #[test]
    fn accepts_valid_block_broadcast_and_pitched_bindings() {
        let logical_shape = Shape::new([4, 8]);
        let scheme = QuantScheme::default().with_level(QuantLevel::block([4]));

        // Contiguous [4, 2] scales = 8 f32 = 32 bytes.
        let valid_scales = make_binding(32, &[4, 2], &[2, 1]);
        assert_eq!(
            validate_scales_binding(&logical_shape, &valid_scales, 1, &scheme, 4, true).unwrap(),
            8
        );

        // Broadcasted read-only [4, 2] scales with row stride 0 backed by 2 f32 = 8 bytes.
        let broadcast_scales = make_binding(8, &[4, 2], &[0, 1]);
        assert_eq!(
            validate_scales_binding(&logical_shape, &broadcast_scales, 1, &scheme, 4, false)
                .unwrap(),
            2
        );
        assert!(
            validate_scales_binding(&logical_shape, &broadcast_scales, 1, &scheme, 4, true)
                .is_err()
        );

        // Pitched writable [4, 5] tensor with row stride 8 -> span = 3 * 8 + 4 + 1 = 29 elements = 116 bytes.
        let pitched = make_binding(128, &[4, 5], &[8, 1]);
        assert_eq!(pitched.validate_writable_in_bounds(4).unwrap(), 29);
    }

    #[test]
    fn validates_expected_packed_values_shape() {
        let scheme = QuantScheme::default(); // Q8F PackedU32(0), num_quants = 4
        let (packed, axis) = expected_quant_values_shape(&Shape::new([4, 10]), &scheme).unwrap();
        assert_eq!(packed.as_slice(), &[4, 3]);
        assert_eq!(axis, Some(1));

        let bad_dim = QuantScheme::default().with_store(QuantStore::PackedU32(2));
        assert!(expected_quant_values_shape(&Shape::new([4, 8]), &bad_dim).is_err());
        assert!(expected_quant_values_shape(&Shape::new([]), &scheme).is_err());
    }
}
