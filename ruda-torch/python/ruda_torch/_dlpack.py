"""Zero-copy DLPack (v0.8 & v1.0+) and ``__cuda_array_interface__`` v3 interop for ``ruda_torch``."""

from __future__ import annotations

from typing import Any

import torch


_DTYPE_TO_TYPESTR: dict[torch.dtype, str] = {
    torch.bool: "|b1",
    torch.uint8: "|u1",
    torch.int8: "|i1",
    torch.int16: "<i2",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.float16: "<f2",
    torch.bfloat16: "<V2",
    torch.float32: "<f4",
    torch.float64: "<f8",
    torch.complex64: "<c8",
    torch.complex128: "<c16",
}

_TYPESTR_TO_DTYPE: dict[str, torch.dtype] = {
    "|b1": torch.bool,
    "b1": torch.bool,
    "?": torch.bool,
    "|u1": torch.uint8,
    "<u1": torch.uint8,
    "u1": torch.uint8,
    "|i1": torch.int8,
    "<i1": torch.int8,
    "i1": torch.int8,
    "<i2": torch.int16,
    "i2": torch.int16,
    "<i4": torch.int32,
    "i4": torch.int32,
    "<i8": torch.int64,
    "i8": torch.int64,
    "<f2": torch.float16,
    "f2": torch.float16,
    "<e": torch.float16,
    "<V2": torch.bfloat16,
    "<f4": torch.float32,
    "f4": torch.float32,
    "<f8": torch.float64,
    "f8": torch.float64,
    "<c8": torch.complex64,
    "c8": torch.complex64,
    "<c16": torch.complex128,
    "c16": torch.complex128,
}


def dlpack_device_for_tensor(tensor: torch.Tensor, *, c_ext: Any, physical_ordinal_fn) -> tuple[int, int]:
    if tensor.device.type != "ruda":
        return tensor.__dlpack_device__()
    dl_type = int(c_ext.active_dlpack_device_type())
    idx = 0 if tensor.device.index is None else int(tensor.device.index)
    phys = 0 if dl_type == 1 else int(physical_ordinal_fn(idx))
    return (dl_type, phys)


def to_dlpack(
    tensor: torch.Tensor,
    *,
    stream: int | None = None,
    max_version: tuple[int, int] | None = None,
    dl_device: tuple[int, int] | None = None,
    copy: bool | None = None,
    c_ext: Any = None,
    physical_ordinal_fn=None,
    synchronize_fn=None,
):
    """Export a ``ruda`` tensor as a zero-copy DLPack PyCapsule (v0.8 or v1.0+)."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"to_dlpack expected a torch.Tensor, got {type(tensor)!r}")
    if tensor.device.type != "ruda":
        kwargs: dict[str, Any] = {}
        if stream is not None:
            kwargs["stream"] = stream
        if max_version is not None:
            kwargs["max_version"] = max_version
        if dl_device is not None:
            kwargs["dl_device"] = dl_device
        if copy is not None:
            kwargs["copy"] = copy
        return _ORIG_DLPACK(tensor, **kwargs)

    if c_ext is None:
        from . import _C as c_ext_mod, _physical_cuda_ordinal, synchronize
        c_ext = c_ext_mod
        physical_ordinal_fn = _physical_cuda_ordinal
        synchronize_fn = synchronize

    src = tensor.resolve_conj().resolve_neg() if (tensor.is_conj() or tensor.is_neg()) else tensor
    native_dl_dev = dlpack_device_for_tensor(src, c_ext=c_ext, physical_ordinal_fn=physical_ordinal_fn)

    # Stream synchronization per Python Array API / DLPack protocol:
    # stream == -1 explicitly requests no synchronization; otherwise ensure queued RUDA kernels
    # have completed or ordered before handing raw pointers to an external consumer stream.
    if stream != -1 and synchronize_fn is not None:
        synchronize_fn(src.device)

    versioned = max_version is not None and tuple(max_version) >= (1, 0)

    if dl_device is not None and tuple(dl_device) != native_dl_dev:
        target_type, target_id = int(dl_device[0]), int(dl_device[1])
        if copy is False:
            raise BufferError(
                f"Cannot export RUDA tensor on DLDevice{native_dl_dev} to DLDevice{dl_device} with copy=False"
            )
        if target_type == 1 and target_id == 0:
            cpu_copy = src.detach().to("cpu")
            kw: dict[str, Any] = {}
            if max_version is not None:
                kw["max_version"] = max_version
            if copy is not None:
                kw["copy"] = True
            return _ORIG_DLPACK(cpu_copy, **kw)
        raise BufferError(f"Unsupported cross-device DLPack export target {dl_device}")

    is_copied = False
    if copy is True:
        src = src.detach().clone()
        is_copied = True

    return c_ext.export_dlpack(
        src,
        int(native_dl_dev[0]),
        int(native_dl_dev[1]),
        bool(versioned),
        bool(is_copied),
    )


def from_dlpack(
    ext_tensor: Any,
    *,
    device: Any = None,
    copy: bool | None = None,
    c_ext: Any = None,
    normalize_device_fn=None,
) -> torch.Tensor:
    """Import an external tensor or DLPack PyCapsule into ``ruda`` (zero-copy when on matching hardware)."""
    if c_ext is None:
        from . import _C as c_ext_mod, _normalize_device_index
        c_ext = c_ext_mod
        normalize_device_fn = _normalize_device_index

    logical_dev = 0 if normalize_device_fn is None else int(normalize_device_fn(device))
    target_dl_device = (
        int(c_ext.active_dlpack_device_type()),
        logical_dev,
    )

    if hasattr(ext_tensor, "__dlpack__"):
        # Fast path: cloning an existing ruda tensor
        if isinstance(ext_tensor, torch.Tensor) and ext_tensor.device.type == "ruda":
            if copy is True or (device is not None and ext_tensor.device.index != logical_dev):
                if copy is False and ext_tensor.device.index != logical_dev:
                    raise BufferError("Zero-copy requested across distinct RUDA device ordinals")
                return ext_tensor.to(f"ruda:{logical_dev}", copy=bool(copy))
            return ext_tensor

        dl_kwargs: dict[str, Any] = {}
        producer_dev = None
        if hasattr(ext_tensor, "__dlpack_device__"):
            try:
                producer_dev = tuple(ext_tensor.__dlpack_device__())
            except Exception:
                producer_dev = None

        # Negotiate DLPack v1.0 when supported by producer, falling back cleanly to v0.8
        try:
            capsule = ext_tensor.__dlpack__(max_version=(1, 0))
        except TypeError:
            capsule = ext_tensor.__dlpack__()
    else:
        capsule = ext_tensor
        producer_dev = None

    return c_ext.import_dlpack(capsule, logical_dev, copy)


def cuda_array_interface_dict(
    tensor: torch.Tensor,
    *,
    c_ext: Any,
) -> dict[str, Any]:
    """Build a ``__cuda_array_interface__`` v3 dictionary for a ``ruda`` tensor on the CUDA backend."""
    if int(c_ext.active_dlpack_device_type()) != 2:
        raise AttributeError(
            f"__cuda_array_interface__ is only available when RUDA uses the 'cuda' backend "
            f"(active backend: {c_ext.active_backend_name()!r}); use DLPack (__dlpack__) instead"
        )
    typestr = _DTYPE_TO_TYPESTR.get(tensor.dtype)
    if typestr is None:
        raise TypeError(f"Unsupported dtype {tensor.dtype} for __cuda_array_interface__")

    shape = tuple(int(s) for s in tensor.shape)
    elem_size = int(tensor.element_size())
    strides_bytes: tuple[int, ...] | None = None
    if not tensor.is_contiguous():
        strides_bytes = tuple(int(st) * elem_size for st in tensor.stride())

    ptr = int(tensor.data_ptr()) if tensor.numel() > 0 else 0
    # Query the underlying native CUstream so consumers (CuPy / Numba / Triton) order properly.
    stream_id = int(c_ext.stream_command(0))
    native_cu_stream = int(c_ext.stream_command(13, stream_id))
    # Per __cuda_array_interface__ v3: stream=1 represents the legacy/default null stream (0x0).
    cai_stream = 1 if native_cu_stream == 0 else native_cu_stream

    return {
        "shape": shape,
        "strides": strides_bytes,
        "typestr": typestr,
        "data": (ptr, False),
        "version": 3,
        "stream": cai_stream,
    }


def from_cuda_array_interface(
    obj: Any,
    *,
    device: Any = None,
    copy: bool = False,
    c_ext: Any = None,
    normalize_device_fn=None,
) -> torch.Tensor:
    """Zero-copy import of any object exposing ``__cuda_array_interface__`` into ``ruda``."""
    if c_ext is None:
        from . import _C as c_ext_mod, _normalize_device_index
        c_ext = c_ext_mod
        normalize_device_fn = _normalize_device_index

    if int(c_ext.active_dlpack_device_type()) != 2:
        raise RuntimeError(
            f"from_cuda_array_interface requires the 'cuda' backend "
            f"(active backend: {c_ext.active_backend_name()!r})"
        )
    iface = getattr(obj, "__cuda_array_interface__", None)
    if not isinstance(iface, dict):
        raise TypeError(f"{type(obj)!r} does not define a valid __cuda_array_interface__ dict")

    shape = [int(d) for d in iface["shape"]]
    typestr = str(iface["typestr"])
    dtype = _TYPESTR_TO_DTYPE.get(typestr)
    if dtype is None:
        raise TypeError(f"Unsupported __cuda_array_interface__ typestr: {typestr!r}")
    data_ptr, read_only = iface["data"]
    if read_only and not copy:
        raise BufferError(
            "Cannot zero-copy import a read-only __cuda_array_interface__ buffer into writable torch.Tensor; "
            "pass copy=True"
        )

    elem_size = torch.empty((), dtype=dtype).element_size()
    raw_strides = iface.get("strides")
    if raw_strides is None:
        strides = []
        running = 1
        for dim in reversed(shape):
            strides.append(running)
            running *= max(1, dim)
        strides.reverse()
    else:
        strides = []
        for sb in raw_strides:
            sb_int = int(sb)
            if sb_int % elem_size != 0:
                raise ValueError(
                    f"__cuda_array_interface__ byte stride {sb_int} is not divisible by element size {elem_size}"
                )
            strides.append(sb_int // elem_size)

    logical_dev = 0 if normalize_device_fn is None else int(normalize_device_fn(device))
    imported = c_ext.import_external_pointer(
        int(data_ptr),
        shape,
        strides,
        dtype,
        logical_dev,
        obj,
    )
    if copy:
        return imported.clone()
    return imported


_ORIG_DLPACK = torch.Tensor.__dlpack__
_ORIG_DLPACK_DEVICE = torch.Tensor.__dlpack_device__
_ORIG_CAI = getattr(torch.Tensor, "__cuda_array_interface__", None)
_HOOKS_INSTALLED = False


def install_tensor_interop_hooks(*, c_ext: Any, physical_ordinal_fn, synchronize_fn) -> None:
    """Install ``__dlpack__``, ``__dlpack_device__``, and ``__cuda_array_interface__`` support for ``ruda`` tensors."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    def _tensor_dlpack(
        self: torch.Tensor,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ):
        if self.device.type == "ruda":
            return to_dlpack(
                self,
                stream=stream,
                max_version=max_version,
                dl_device=dl_device,
                copy=copy,
                c_ext=c_ext,
                physical_ordinal_fn=physical_ordinal_fn,
                synchronize_fn=synchronize_fn,
            )
        kwargs: dict[str, Any] = {}
        if stream is not None:
            kwargs["stream"] = stream
        if max_version is not None:
            kwargs["max_version"] = max_version
        if dl_device is not None:
            kwargs["dl_device"] = dl_device
        if copy is not None:
            kwargs["copy"] = copy
        return _ORIG_DLPACK(self, **kwargs)

    def _tensor_dlpack_device(self: torch.Tensor) -> tuple[int, int]:
        if self.device.type == "ruda":
            return dlpack_device_for_tensor(
                self, c_ext=c_ext, physical_ordinal_fn=physical_ordinal_fn
            )
        return _ORIG_DLPACK_DEVICE(self)

    def _tensor_cai_getter(self: torch.Tensor) -> dict[str, Any]:
        if self.device.type == "ruda":
            return cuda_array_interface_dict(self, c_ext=c_ext)
        if _ORIG_CAI is not None and hasattr(_ORIG_CAI, "__get__"):
            return _ORIG_CAI.__get__(self, torch.Tensor)
        raise AttributeError(
            f"Tensor on device {self.device} does not support __cuda_array_interface__"
        )

    torch.Tensor.__dlpack__ = _tensor_dlpack  # type: ignore[method-assign]
    torch.Tensor.__dlpack_device__ = _tensor_dlpack_device  # type: ignore[method-assign]
    torch.Tensor.__cuda_array_interface__ = property(_tensor_cai_getter)  # type: ignore[assignment]
    _HOOKS_INSTALLED = True
