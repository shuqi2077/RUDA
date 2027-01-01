use alloc::{format, string::String, vec::Vec};
use core::marker::PhantomData;

use ruda_core::backtrace::BackTrace;
use ruda_core::ir::AddressType;
use ruda::runtime::server::{CopyDescriptor, LaunchError};
use ruda_core::tensor::{Shape, Strides};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    compute::{KernelBuilder, KernelLauncher},
    ir::Id,
    prelude::{ArrayArg, ArrayBinding, RudaPrimitive, LaunchArg, LaunchMarker, NativeExpand},
};

use super::Tensor;

/// Argument to be used for [tensors](Tensor) passed as arguments to kernels.
#[derive(Debug)]
pub enum TensorArg<R: LaunchMarker = ()> {
    /// The tensor is passed with a tensor handle.
    Handle {
        /// The tensor handle.
        handle: TensorBinding<R>,
    },
    /// The tensor is aliasing another input tensor.
    Alias {
        /// The position of the input tensor.
        input_pos: usize,
        strides: Strides,
        shape: Shape,
    },
}

/// Tensor representation with a reference to the [server handle](ruda::runtime::server::Handle),
/// the strides and the shape.
pub struct TensorBinding<R: LaunchMarker = ()> {
    pub handle: ruda::runtime::server::Binding,
    pub strides: Strides,
    pub shape: Shape,
    pub runtime: PhantomData<R>,
}

impl<R: LaunchMarker> Clone for TensorBinding<R> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
            strides: self.strides.clone(),
            shape: self.shape.clone(),
            runtime: PhantomData,
        }
    }
}

impl<R: LaunchMarker> TensorBinding<R> {
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Checked product of all shape dimensions.
    pub fn checked_num_elements(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
    }

    /// Checked scalar element span (`max_linear_offset + 1`, or `0` when any dimension is `0`).
    /// Returns `None` if `shape.len() != strides.len()` or if any arithmetic overflows `usize`.
    pub fn checked_element_span(&self) -> Option<usize> {
        if self.shape.len() != self.strides.len() {
            return None;
        }
        let num_elems = self.checked_num_elements()?;
        if num_elems == 0 {
            return Some(0);
        }
        let max_offset = self
            .shape
            .iter()
            .zip(self.strides.iter())
            .try_fold(0usize, |acc, (&size, &stride)| {
                (size - 1)
                    .checked_mul(stride)
                    .and_then(|term| acc.checked_add(term))
            })?;
        max_offset.checked_add(1)
    }

    /// Whether distinct logical indices map to distinct physical element offsets.
    pub fn is_nonoverlapping(&self) -> bool {
        if self.shape.len() != self.strides.len() {
            return false;
        }
        if self.shape.contains(&0) {
            return true;
        }
        let mut dims: Vec<(usize, usize)> = self
            .shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .filter(|&(size, _)| size > 1)
            .collect();
        if dims.iter().any(|&(_, stride)| stride == 0) {
            return false;
        }
        dims.sort_unstable_by_key(|&(_, stride)| stride);
        let mut max_offset = 0usize;
        for (size, stride) in dims {
            if stride <= max_offset {
                return false;
            }
            let Some(term) = (size - 1).checked_mul(stride) else {
                return false;
            };
            let Some(next) = max_offset.checked_add(term) else {
                return false;
            };
            max_offset = next;
        }
        true
    }

    /// Validate that `shape`, `strides`, and handle offsets fit within `handle.size_in_used()`
    /// for elements of `elem_size` bytes, returning the scalar element span.
    #[allow(clippy::result_large_err)]
    pub fn validate_in_bounds(&self, elem_size: usize) -> Result<usize, LaunchError> {
        let invalid = |reason: String| LaunchError::Unknown {
            reason,
            backtrace: BackTrace::capture(),
        };
        if elem_size == 0 {
            return Err(invalid("Tensor element size must be non-zero".into()));
        }
        if !self.handle.has_valid_offsets() {
            return Err(invalid(
                "Tensor binding offsets exceed backing allocation size".into(),
            ));
        }
        if !self
            .handle
            .offset_start
            .unwrap_or(0)
            .is_multiple_of(elem_size as u64)
        {
            return Err(invalid(
                "Tensor binding offset is not aligned to element size".into(),
            ));
        }
        let span = self.checked_element_span().ok_or_else(|| {
            invalid("Tensor binding shape and strides mismatch or overflow".into())
        })?;
        let required_bytes = (span as u64)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| invalid("Tensor binding byte span overflows u64".into()))?;
        let available_bytes = self.handle.size_in_used();
        if required_bytes > available_bytes {
            return Err(invalid(format!(
                "Tensor binding span ({required_bytes} bytes) exceeds backing allocation ({available_bytes} bytes)"
            )));
        }
        Ok(span)
    }

    /// Validate bounds, alignment, and non-overlapping strides for a writable output binding.
    #[allow(clippy::result_large_err)]
    pub fn validate_writable_in_bounds(&self, elem_size: usize) -> Result<usize, LaunchError> {
        let span = self.validate_in_bounds(elem_size)?;
        if !self.is_nonoverlapping() {
            return Err(LaunchError::Unknown {
                reason: "Writable tensor binding has overlapping strides".into(),
                backtrace: BackTrace::capture(),
            });
        }
        Ok(span)
    }

    /// Address type required to fully index this tensor handle, assuming scalar access.
    pub fn required_address_type(&self, elem_size: usize) -> AddressType {
        AddressType::from_len(self.handle.size() as usize / elem_size)
    }
}

impl<R: LaunchMarker> core::fmt::Debug for TensorBinding<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "TensorHandleRef {{ strides: {:?}, shape: {:?} }}",
            self.strides, self.shape
        )
    }
}

/// Compilation argument for a [tensor](Tensor).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct TensorCompilationArg {
    pub inplace: Option<Id>,
}

impl<C: RudaPrimitive> LaunchArg for Tensor<C> {
    type RuntimeArg<R: LaunchMarker> = TensorArg<R>;
    type CompilationArg = TensorCompilationArg;

    fn register<R: LaunchMarker>(
        arg: Self::RuntimeArg<R>,
        launcher: &mut KernelLauncher<R>,
    ) -> Self::CompilationArg {
        let ty = launcher.with_scope(|scope| C::as_type(scope));
        let compilation_arg = match &arg {
            TensorArg::Handle { .. } => TensorCompilationArg { inplace: None },
            TensorArg::Alias { input_pos, .. } => TensorCompilationArg {
                inplace: Some(*input_pos as Id),
            },
        };
        launcher.register_tensor(arg, ty);
        compilation_arg
    }

    fn expand(_arg: &Self::CompilationArg, builder: &mut KernelBuilder) -> NativeExpand<Tensor<C>> {
        builder.input_tensor(C::as_type(&builder.scope)).into()
    }
    fn expand_output(
        arg: &Self::CompilationArg,
        builder: &mut KernelBuilder,
    ) -> NativeExpand<Tensor<C>> {
        match arg.inplace {
            Some(id) => builder.inplace_output(id).into(),
            None => builder.output_tensor(C::as_type(&builder.scope)).into(),
        }
    }
}

impl<R: LaunchMarker> TensorArg<R> {
    /// Create a new tensor argument specified with its vectorization factor.
    ///
    /// # Safety
    ///
    /// If you provide wrong strides or shapes, it might create undefined behavior caused by
    /// out-of-bound reads and writes.
    pub unsafe fn from_raw_parts(
        handle: ruda::runtime::server::Handle,
        strides: Strides,
        shape: Shape,
    ) -> Self {
        unsafe { Self::from_raw_parts_binding(handle.binding(), strides, shape) }
    }

    pub(crate) unsafe fn from_raw_parts_binding(
        handle: ruda::runtime::server::Binding,
        strides: Strides,
        shape: Shape,
    ) -> Self {
        unsafe {
            Self::Handle {
                handle: TensorBinding::from_raw_parts_binding(handle, strides, shape),
            }
        }
    }

    /// Create an alias argument.
    pub fn into_alias(self, position: usize) -> Self {
        match self {
            TensorArg::Handle { handle } => handle.into_alias(position),
            alias @ TensorArg::Alias { .. } => alias,
        }
    }

    pub fn size(&self) -> usize {
        match self {
            TensorArg::Handle { handle } => handle.size(),
            TensorArg::Alias { shape, .. } => shape.iter().product(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            TensorArg::Handle { handle } => &handle.shape,
            TensorArg::Alias { shape, .. } => shape,
        }
    }

    pub fn strides(&self) -> &[usize] {
        match self {
            TensorArg::Handle { handle } => &handle.strides,
            TensorArg::Alias { strides, .. } => strides,
        }
    }
}

impl<R: LaunchMarker> TensorArg<R> {
    pub fn into_array_arg(self) -> ArrayArg<R> {
        match self {
            TensorArg::Handle { handle } => {
                let handle = unsafe {
                    let size = handle.size();
                    ArrayBinding::from_raw_parts_binding(handle.handle, size)
                };
                ArrayArg::Handle { handle }
            }
            TensorArg::Alias {
                input_pos, shape, ..
            } => ArrayArg::Alias {
                input_pos,
                length: [shape.iter().product()],
            },
        }
    }
}

impl<R: LaunchMarker> TensorBinding<R> {
    /// Convert the handle into a [tensor argument](TensorArg).
    pub fn into_tensor_arg(self) -> TensorArg<R> {
        unsafe { TensorArg::from_raw_parts_binding(self.handle, self.strides, self.shape) }
    }
    /// Convert the handle into a [tensor argument](TensorArg).
    pub fn into_alias(self, index: usize) -> TensorArg<R> {
        TensorArg::Alias {
            input_pos: index,
            strides: self.strides,
            shape: self.shape,
        }
    }
    /// Convert the handle into a [tensor argument](TensorArg).
    pub fn as_alias(&self, index: usize) -> TensorArg<R> {
        TensorArg::Alias {
            input_pos: index,
            strides: self.strides.clone(),
            shape: self.shape.clone(),
        }
    }
    /// Convert the handle into an [array argument](ArrayArg).
    pub fn into_array_arg(self) -> ArrayArg<R> {
        let length = self.shape.iter().product();
        unsafe { ArrayArg::from_raw_parts_binding(self.handle, length) }
    }

    /// Create a handle from raw parts.
    ///
    /// # Safety
    ///
    /// If you provide wrong strides or shapes, it might create undefined behavior caused by
    /// out-of-bounds reads and writes.
    pub unsafe fn from_raw_parts(
        handle: ruda::runtime::server::Handle,
        strides: Strides,
        shape: Shape,
    ) -> Self {
        unsafe { Self::from_raw_parts_binding(handle.binding(), strides, shape) }
    }

    /// Create a handle from raw parts.
    ///
    /// # Safety
    ///
    /// If you provide wrong strides or shapes, it might create undefined behavior caused by
    /// out-of-bounds reads and writes.
    pub unsafe fn from_raw_parts_binding(
        handle: ruda::runtime::server::Binding,
        strides: Strides,
        shape: Shape,
    ) -> Self {
        Self {
            handle,
            strides,
            shape,
            runtime: PhantomData,
        }
    }

    pub fn into_copy_descriptor(self, elem_size: usize) -> CopyDescriptor {
        CopyDescriptor {
            handle: self.handle,
            shape: self.shape,
            strides: self.strides,
            elem_size,
        }
    }
}
