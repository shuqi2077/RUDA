"""Opt-in ``torch.cuda`` compatibility redirection onto the native ``ruda`` device.

Importing :mod:`ruda_torch` keeps ``torch.cuda`` and ``ruda`` strictly separate by
default. Calling :func:`transfer_to_ruda` (or entering :func:`cuda_compat`, or
importing :mod:`ruda_torch.contrib.transfer_to_ruda`) redirects Python-level CUDA
device references—such as ``.cuda()``, ``.to("cuda")``, ``torch.device("cuda")``,
tensor factory ``device="cuda"`` arguments, ``torch.autocast("cuda")``, and
``torch.cuda.*`` device/stream/memory/RNG queries—onto ``ruda``.

This layer operates at the Python/PyTorch API boundary. Precompiled third-party C++
CUDA extensions that invoke ``TORCH_CHECK(tensor.is_cuda())`` or launch raw CUDA
Runtime kernels directly against ``at::cuda`` still require native ``torch.cuda``
tensors and are intentionally not disguised by default (``patch_is_cuda=False``).
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import importlib.abc
import os
import secrets
import sys
import threading
from typing import Any

import torch
from torch import nn

_ORIG_TORCH_DEVICE = torch.device
_ORIG_TORCH_GENERATOR = torch.Generator
_ORIG_TENSOR_CUDA = torch.Tensor.cuda
_ORIG_TENSOR_TO = torch.Tensor.to
_ORIG_TENSOR_BFLOAT16 = torch.Tensor.bfloat16
_ORIG_TENSOR_TYPE = torch.Tensor.type
_ORIG_TENSOR_PIN_MEMORY = torch.Tensor.pin_memory

_LEGACY_CUDA_DTYPE_NAMES: dict[str, torch.dtype] = {
    "torch.cuda.FloatTensor": torch.float32,
    "torch.cuda.DoubleTensor": torch.float64,
    "torch.cuda.HalfTensor": torch.float16,
    "torch.cuda.BFloat16Tensor": torch.bfloat16,
    "torch.cuda.ByteTensor": torch.uint8,
    "torch.cuda.CharTensor": torch.int8,
    "torch.cuda.ShortTensor": torch.int16,
    "torch.cuda.IntTensor": torch.int32,
    "torch.cuda.LongTensor": torch.int64,
    "torch.cuda.BoolTensor": torch.bool,
}
_LEGACY_CUDA_TENSOR_CLASSES: dict[Any, torch.dtype] = {
    getattr(torch.cuda, cls_name): dt
    for cls_name, dt in (
        ("FloatTensor", torch.float32),
        ("DoubleTensor", torch.float64),
        ("HalfTensor", torch.float16),
        ("BFloat16Tensor", torch.bfloat16),
        ("ByteTensor", torch.uint8),
        ("CharTensor", torch.int8),
        ("ShortTensor", torch.int16),
        ("IntTensor", torch.int32),
        ("LongTensor", torch.int64),
        ("BoolTensor", torch.bool),
    )
    if hasattr(torch.cuda, cls_name)
}
_ORIG_TENSOR_IS_CUDA = torch.Tensor.__dict__.get("is_cuda")
_ORIG_HAS_OWN_TENSOR_IS_CUDA = "is_cuda" in torch.Tensor.__dict__
_ORIG_MODULE_CUDA = nn.Module.cuda
_ORIG_MODULE_TO = nn.Module.to
_ORIG_MODULE_BFLOAT16 = nn.Module.bfloat16
_ORIG_MODULE_TO_EMPTY = getattr(nn.Module, "to_empty", None)
_ORIG_LOAD = torch.load
_ORIG_SET_DEFAULT_DEVICE = getattr(torch, "set_default_device", None)

_ORIG_UNTYPED_STORAGE = getattr(torch, "UntypedStorage", None)
_ORIG_UNTYPED_STORAGE_CUDA = (
    getattr(_ORIG_UNTYPED_STORAGE, "cuda", None)
    if _ORIG_UNTYPED_STORAGE is not None
    else None
)
_ORIG_CUDA_DESERIALIZE = getattr(torch.serialization, "_cuda_deserialize", None)

_ORIG_TORCH_AUTOCAST = torch.autocast
_ORIG_AMP_AUTOCAST = getattr(torch.amp, "autocast", None)
_ORIG_CUDA_AMP_AUTOCAST = getattr(torch.cuda.amp, "autocast", None)
_ORIG_AMP_GRAD_SCALER = getattr(torch.amp, "GradScaler", None)
_ORIG_CUDA_AMP_GRAD_SCALER = getattr(torch.cuda.amp, "GradScaler", None)
_ORIG_IS_AUTOCAST_ENABLED = getattr(torch, "is_autocast_enabled", None)
_ORIG_GET_AUTOCAST_DTYPE = getattr(torch, "get_autocast_dtype", None)
_ORIG_SET_AUTOCAST_ENABLED = getattr(torch, "set_autocast_enabled", None)
_ORIG_SET_AUTOCAST_DTYPE = getattr(torch, "set_autocast_dtype", None)
_ORIG_IS_AUTOCAST_GPU_ENABLED = getattr(torch, "is_autocast_gpu_enabled", None)
_ORIG_GET_AUTOCAST_GPU_DTYPE = getattr(torch, "get_autocast_gpu_dtype", None)
_ORIG_SET_AUTOCAST_GPU_DTYPE = getattr(torch, "set_autocast_gpu_dtype", None)

_FACTORY_NAMES = (
    "empty",
    "empty_strided",
    "empty_quantized",
    "zeros",
    "ones",
    "full",
    "arange",
    "linspace",
    "logspace",
    "eye",
    "rand",
    "randn",
    "randint",
    "randperm",
    "tensor",
    "as_tensor",
    "asarray",
    "frombuffer",
    "sparse_coo_tensor",
    "sparse_csr_tensor",
    "sparse_csc_tensor",
    "sparse_bsr_tensor",
    "sparse_bsc_tensor",
    "tril_indices",
    "triu_indices",
    "bartlett_window",
    "blackman_window",
    "hamming_window",
    "hann_window",
    "kaiser_window",
    "empty_like",
    "zeros_like",
    "ones_like",
    "full_like",
    "rand_like",
    "randn_like",
    "randint_like",
    "normal",
)
_ORIG_FACTORIES: dict[str, Any] = {
    name: getattr(torch, name) for name in _FACTORY_NAMES if hasattr(torch, name)
}

_TENSOR_NEW_NAMES = (
    "new_empty",
    "new_zeros",
    "new_ones",
    "new_full",
    "new_tensor",
)
_ORIG_TENSOR_NEW: dict[str, Any] = {
    name: getattr(torch.Tensor, name)
    for name in _TENSOR_NEW_NAMES
    if hasattr(torch.Tensor, name)
}

_ORIG_SDP_KERNEL = getattr(torch.backends.cuda, "sdp_kernel", None)

_state_lock = threading.RLock()
_bypass_tls = threading.local()
_enabled = False
_target_type = "ruda"
_coerce_bf16 = False
_active_options: dict[str, Any] | None = None
_saved_torch_cuda_attrs: dict[str, tuple[bool, Any]] = {}
_saved_dist_attrs: dict[str, tuple[bool, Any]] = {}
_saved_transformers_attrs: list[tuple[Any, str, Any]] = []
_saved_env: dict[str, str | None] = {}
_transformers_hook: _TransformersImportHook | None = None


def _is_bypassed() -> bool:
    return not _enabled or bool(getattr(_bypass_tls, "suspended", False))


@contextmanager
def suspend_cuda_compat():
    """Temporarily bypass CUDA-to-RUDA redirection on the current thread."""
    previous = getattr(_bypass_tls, "suspended", False)
    _bypass_tls.suspended = True
    try:
        yield
    finally:
        _bypass_tls.suspended = previous


def is_cuda_compat_enabled() -> bool:
    """Return ``True`` when ``torch.cuda`` redirection onto RUDA is active."""
    return _enabled


def _pkg() -> Any:
    package_name = __package__
    if package_name and package_name in sys.modules:
        return sys.modules[package_name]
    return getattr(torch, _target_type, None)


def _current_device_index() -> int:
    pkg = _pkg()
    fn = getattr(pkg, "current_device", None)
    if callable(fn):
        return int(fn())
    return 0


def _device_count() -> int:
    pkg = _pkg()
    fn = getattr(pkg, "device_count", None)
    if callable(fn):
        return int(fn())
    return 1


def _parse_cuda_string(text: str) -> tuple[bool, int | None]:
    stripped = text.strip()
    if stripped == "cuda":
        return True, None
    if stripped.startswith("cuda:"):
        suffix = stripped[5:].strip()
        if not suffix:
            raise ValueError(f"Invalid device string: {text!r}")
        return True, int(suffix)
    return False, None


def remap_cuda_device(device: Any, *, allow_int: bool = False) -> Any:
    """Translate a ``cuda`` device specification to the active ``ruda`` device.

    Non-CUDA devices (``"cpu"``, ``"meta"``, ``"ruda:0"``, dtypes, tensors) are
    returned unchanged. Integer ordinals are translated only when ``allow_int=True``.
    """
    if device is None:
        return None
    if allow_int and type(device) is int:
        return _ORIG_TORCH_DEVICE(_target_type, device)
    if isinstance(device, str):
        matched, idx = _parse_cuda_string(device)
        if matched:
            return (
                _ORIG_TORCH_DEVICE(_target_type)
                if idx is None
                else _ORIG_TORCH_DEVICE(_target_type, idx)
            )
        return device
    if isinstance(device, _ORIG_TORCH_DEVICE):
        if device.type == "cuda":
            return (
                _ORIG_TORCH_DEVICE(_target_type)
                if device.index is None
                else _ORIG_TORCH_DEVICE(_target_type, device.index)
            )
        return device
    return device


def _resolve_explicit_cuda_target(device: Any = None) -> torch.device:
    if device is None:
        return _ORIG_TORCH_DEVICE(_target_type, _current_device_index())
    if type(device) is int:
        return _ORIG_TORCH_DEVICE(_target_type, device)
    if isinstance(device, str):
        matched, idx = _parse_cuda_string(device)
        if matched:
            return _ORIG_TORCH_DEVICE(
                _target_type, _current_device_index() if idx is None else idx
            )
        parsed = _ORIG_TORCH_DEVICE(device)
        if parsed.type == _target_type:
            return (
                _ORIG_TORCH_DEVICE(_target_type, _current_device_index())
                if parsed.index is None
                else parsed
            )
        raise ValueError(f"Expected a cuda or {_target_type} device, got {device!r}")
    if isinstance(device, _ORIG_TORCH_DEVICE):
        if device.type in ("cuda", _target_type):
            return _ORIG_TORCH_DEVICE(
                _target_type,
                _current_device_index() if device.index is None else device.index,
            )
        raise ValueError(f"Expected a cuda or {_target_type} device, got {device!r}")
    raise TypeError(f"Invalid device specification: {device!r}")


def _normalize_cuda_arg_for_ruda(device: Any = None) -> Any:
    """Convert ``None``, ``int``, ``'cuda:i'`` or ``device('cuda', i)`` for ``ruda_torch`` APIs."""
    if device is None or type(device) is int:
        return device
    return remap_cuda_device(device)


def _maybe_coerce_dtype(dtype: Any) -> Any:
    if _coerce_bf16 and dtype is torch.bfloat16:
        return torch.float16
    return dtype


def _remap_to_call(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if args:
        new_args = list(args)
        changed = False
        remapped = remap_cuda_device(new_args[0], allow_int=True)
        if remapped is not new_args[0]:
            new_args[0] = remapped
            changed = True
        if _coerce_bf16:
            for idx, item in enumerate(new_args):
                if item is torch.bfloat16:
                    new_args[idx] = torch.float16
                    changed = True
        if changed:
            args = tuple(new_args)
    if "device" in kwargs:
        dev = kwargs["device"]
        remapped = remap_cuda_device(dev, allow_int=True)
        if remapped is not dev:
            kwargs = dict(kwargs)
            kwargs["device"] = remapped
    if _coerce_bf16 and kwargs.get("dtype") is torch.bfloat16:
        kwargs = dict(kwargs)
        kwargs["dtype"] = torch.float16
    return args, kwargs


def _remap_new_call(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    changed = False
    new_args = []
    for item in args:
        remapped = remap_cuda_device(item, allow_int=False)
        if remapped is not item:
            changed = True
        new_args.append(remapped)
    if changed:
        args = tuple(new_args)
    if "device" in kwargs:
        dev = kwargs["device"]
        remapped = remap_cuda_device(dev, allow_int=True)
        if remapped is not dev:
            kwargs = dict(kwargs)
            kwargs["device"] = remapped
    if _coerce_bf16 and kwargs.get("dtype") is torch.bfloat16:
        kwargs = dict(kwargs)
        kwargs["dtype"] = torch.float16
    return args, kwargs


class _DeviceProxyMeta(type):
    def __call__(cls, *args: Any, **kwargs: Any) -> torch.device:
        if _is_bypassed():
            return _ORIG_TORCH_DEVICE(*args, **kwargs)
        if len(args) == 1 and not kwargs:
            arg = args[0]
            if type(arg) is int:
                return _ORIG_TORCH_DEVICE(_target_type, arg)
            remapped = remap_cuda_device(arg, allow_int=False)
            if isinstance(remapped, _ORIG_TORCH_DEVICE):
                return remapped
            return _ORIG_TORCH_DEVICE(remapped)
        if len(args) == 2 and not kwargs and args[0] == "cuda":
            return _ORIG_TORCH_DEVICE(_target_type, args[1])
        if kwargs.get("type") == "cuda":
            kwargs = dict(kwargs)
            kwargs["type"] = _target_type
        elif args and args[0] == "cuda":
            args = (_target_type, *args[1:])
        return _ORIG_TORCH_DEVICE(*args, **kwargs)

    def __instancecheck__(cls, instance: Any) -> bool:
        return isinstance(instance, _ORIG_TORCH_DEVICE)

    def __subclasscheck__(cls, subclass: type) -> bool:
        return issubclass(subclass, _ORIG_TORCH_DEVICE)


class _CompatDevice(metaclass=_DeviceProxyMeta):
    """Drop-in ``torch.device`` constructor proxy preserving ``isinstance`` semantics."""


class _GeneratorProxyMeta(type):
    def __call__(cls, device: Any = "cpu") -> torch.Generator:
        if _is_bypassed():
            return _ORIG_TORCH_GENERATOR(device)
        return _ORIG_TORCH_GENERATOR(remap_cuda_device(device, allow_int=True))

    def __instancecheck__(cls, instance: Any) -> bool:
        return isinstance(instance, _ORIG_TORCH_GENERATOR)

    def __subclasscheck__(cls, subclass: type) -> bool:
        return issubclass(subclass, _ORIG_TORCH_GENERATOR)


class _CompatGenerator(metaclass=_GeneratorProxyMeta):
    """Drop-in ``torch.Generator`` constructor proxy translating ``device='cuda'``."""


def _wrap_factory(fn: Any) -> Any:
    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if not _is_bypassed():
            if "device" in kwargs:
                dev = kwargs["device"]
                remapped = remap_cuda_device(dev, allow_int=True)
                if remapped is not dev:
                    kwargs = dict(kwargs)
                    kwargs["device"] = remapped
            if _coerce_bf16 and kwargs.get("dtype") is torch.bfloat16:
                kwargs = dict(kwargs)
                kwargs["dtype"] = torch.float16
        return fn(*args, **kwargs)

    return _wrapped


def _compat_tensor_cuda(
    self: torch.Tensor,
    device: Any = None,
    non_blocking: bool = False,
    memory_format: torch.memory_format = torch.preserve_format,
) -> torch.Tensor:
    if _is_bypassed():
        return _ORIG_TENSOR_CUDA(
            self, device=device, non_blocking=non_blocking, memory_format=memory_format
        )
    target = _resolve_explicit_cuda_target(device)
    if _coerce_bf16 and self.dtype is torch.bfloat16:
        fp16_self = _ORIG_TENSOR_TO(self, dtype=torch.float16)
        return _ORIG_TENSOR_TO(
            fp16_self, target, non_blocking=non_blocking, memory_format=memory_format
        )
    return _ORIG_TENSOR_TO(
        self, target, non_blocking=non_blocking, memory_format=memory_format
    )


def _compat_tensor_bfloat16(
    self: torch.Tensor, memory_format: torch.memory_format = torch.preserve_format
) -> torch.Tensor:
    if not _is_bypassed() and _coerce_bf16:
        return _ORIG_TENSOR_TO(self, dtype=torch.float16, memory_format=memory_format)
    return _ORIG_TENSOR_BFLOAT16(self, memory_format=memory_format)


def _compat_tensor_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    if not _is_bypassed():
        args, kwargs = _remap_to_call(args, kwargs)
        if _coerce_bf16 and self.dtype is torch.bfloat16:
            self = _ORIG_TENSOR_TO(self, dtype=torch.float16)
    return _ORIG_TENSOR_TO(self, *args, **kwargs)


def _compat_tensor_type(
    self: torch.Tensor,
    dtype: Any = None,
    non_blocking: bool = False,
    **kwargs: Any,
) -> Any:
    if not _is_bypassed() and dtype is not None:
        mapped_dtype = None
        if isinstance(dtype, str):
            mapped_dtype = _LEGACY_CUDA_DTYPE_NAMES.get(dtype)
        elif isinstance(dtype, type):
            mapped_dtype = _LEGACY_CUDA_TENSOR_CLASSES.get(dtype)
        if mapped_dtype is not None:
            return _ORIG_TENSOR_TO(
                self,
                _resolve_explicit_cuda_target(),
                dtype=_maybe_coerce_dtype(mapped_dtype),
                non_blocking=non_blocking,
            )
        if _coerce_bf16 and dtype is torch.bfloat16:
            return _ORIG_TENSOR_TO(self, dtype=torch.float16, non_blocking=non_blocking)
    if dtype is None:
        return _ORIG_TENSOR_TYPE(self)
    return _ORIG_TENSOR_TYPE(self, dtype, non_blocking=non_blocking, **kwargs)


def _compat_tensor_pin_memory(self: torch.Tensor, device: Any = None) -> torch.Tensor:
    if _is_bypassed():
        return _ORIG_TENSOR_PIN_MEMORY(self, device=device)
    if self.device.type == _target_type:
        return self
    return self


def _wrap_tensor_new(fn: Any) -> Any:
    @functools.wraps(fn)
    def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not _is_bypassed():
            args, kwargs = _remap_new_call(args, kwargs)
        return fn(self, *args, **kwargs)

    return _wrapped


def _compat_module_cuda(self: nn.Module, device: Any = None) -> nn.Module:
    if _is_bypassed():
        return _ORIG_MODULE_CUDA(self, device=device)
    target = _resolve_explicit_cuda_target(device)
    if _coerce_bf16:
        return self._apply(
            lambda t: _ORIG_TENSOR_TO(
                _ORIG_TENSOR_TO(t, dtype=torch.float16)
                if t.dtype is torch.bfloat16
                else t,
                target,
            )
        )
    return self._apply(lambda t: _ORIG_TENSOR_TO(t, target))


def _compat_module_to(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
    if not _is_bypassed():
        args, kwargs = _remap_to_call(args, kwargs)
        if _coerce_bf16:
            self._apply(
                lambda t: _ORIG_TENSOR_TO(t, dtype=torch.float16)
                if t.dtype is torch.bfloat16
                else t
            )
    return _ORIG_MODULE_TO(self, *args, **kwargs)


def _compat_module_bfloat16(self: nn.Module) -> nn.Module:
    if not _is_bypassed() and _coerce_bf16:
        return self._apply(
            lambda t: _ORIG_TENSOR_TO(t, dtype=torch.float16) if t.is_floating_point() else t
        )
    return _ORIG_MODULE_BFLOAT16(self)


def _compat_module_to_empty(
    self: nn.Module, *, device: Any, recurse: bool = True
) -> nn.Module:
    if not _is_bypassed():
        device = remap_cuda_device(device, allow_int=True)
    return _ORIG_MODULE_TO_EMPTY(self, device=device, recurse=recurse)


def _compat_set_default_device(device: Any) -> None:
    if not _is_bypassed():
        device = remap_cuda_device(device, allow_int=True)
    _ORIG_SET_DEFAULT_DEVICE(device)


def _remap_map_location(map_location: Any) -> Any:
    if map_location is None:

        def _default_location(storage: Any, location: str) -> Any:
            if isinstance(location, str) and (
                location == "cuda" or location.startswith("cuda:")
            ):
                return _move_storage_to_target(
                    storage, _resolve_explicit_cuda_target(location)
                )
            return None

        return _default_location

    if (
        isinstance(map_location, (str, _ORIG_TORCH_DEVICE))
        or type(map_location) is int
    ):
        remapped = remap_cuda_device(map_location, allow_int=True)
        if isinstance(remapped, _ORIG_TORCH_DEVICE):
            return lambda storage, _loc: _move_storage_to_target(storage, remapped)
        return remapped

    if isinstance(map_location, dict):

        def _dict_location(storage: Any, location: str) -> Any:
            if location in map_location:
                mapped = remap_cuda_device(map_location[location], allow_int=True)
                target = (
                    mapped
                    if isinstance(mapped, _ORIG_TORCH_DEVICE)
                    else _ORIG_TORCH_DEVICE(mapped)
                )
                return _move_storage_to_target(storage, target)
            if isinstance(location, str) and (
                location == "cuda" or location.startswith("cuda:")
            ):
                return _move_storage_to_target(
                    storage, _resolve_explicit_cuda_target(location)
                )
            return None

        return _dict_location

    if callable(map_location):

        def _wrapped_location(storage: Any, location: str) -> Any:
            result = map_location(storage, location)
            if (
                isinstance(result, (str, _ORIG_TORCH_DEVICE))
                or type(result) is int
            ):
                remapped = remap_cuda_device(result, allow_int=True)
                target = (
                    remapped
                    if isinstance(remapped, _ORIG_TORCH_DEVICE)
                    else _ORIG_TORCH_DEVICE(remapped)
                )
                return _move_storage_to_target(storage, target)
            return result

        return _wrapped_location
    return map_location


def _move_storage_to_target(storage: Any, target: torch.device) -> Any:
    if target.type == "cpu":
        return storage.cpu() if hasattr(storage, "cpu") else storage
    mover = getattr(storage, target.type, None)
    if callable(mover):
        idx = _current_device_index() if target.index is None else target.index
        return mover(idx)
    if hasattr(storage, "size") and hasattr(storage, "copy_"):
        nbytes = int(storage.size())
        dst = _ORIG_FACTORIES["empty"](
            nbytes, dtype=torch.uint8, device=target
        ).untyped_storage()
        dst.copy_(storage)
        return dst
    return storage


def _compat_untyped_storage_cuda(
    self: Any, device: Any = None, non_blocking: bool = False, **kwargs: Any
) -> Any:
    if _is_bypassed() and _ORIG_UNTYPED_STORAGE_CUDA is not None:
        return _ORIG_UNTYPED_STORAGE_CUDA(
            self, device=device, non_blocking=non_blocking, **kwargs
        )
    target = _resolve_explicit_cuda_target(device)
    mover = getattr(self, _target_type, None)
    if callable(mover):
        return mover(target.index, non_blocking=non_blocking, **kwargs)
    return _move_storage_to_target(self, target)


def _compat_cuda_deserialize(obj: Any, location: str) -> Any:
    if _is_bypassed() and _ORIG_CUDA_DESERIALIZE is not None:
        return _ORIG_CUDA_DESERIALIZE(obj, location)
    target = _resolve_explicit_cuda_target(location)
    return _move_storage_to_target(obj, target)


def _compat_load(*args: Any, **kwargs: Any) -> Any:
    if not _is_bypassed():
        if len(args) >= 2:
            args = (args[0], _remap_map_location(args[1]), *args[2:])
        elif "map_location" in kwargs:
            kwargs = dict(kwargs)
            kwargs["map_location"] = _remap_map_location(kwargs["map_location"])
        else:
            kwargs = dict(kwargs)
            kwargs["map_location"] = _remap_map_location(None)
    return _ORIG_LOAD(*args, **kwargs)


class _CompatAutocast(_ORIG_TORCH_AUTOCAST):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if not _is_bypassed():
            if args:
                first = args[0]
                if (
                    isinstance(first, str)
                    and (first == "cuda" or first.startswith("cuda:"))
                ) or (
                    isinstance(first, _ORIG_TORCH_DEVICE) and first.type == "cuda"
                ):
                    args = (_target_type, *args[1:])
            elif "device_type" in kwargs:
                dt = kwargs["device_type"]
                if (
                    isinstance(dt, str) and (dt == "cuda" or dt.startswith("cuda:"))
                ) or (isinstance(dt, _ORIG_TORCH_DEVICE) and dt.type == "cuda"):
                    kwargs = dict(kwargs)
                    kwargs["device_type"] = _target_type
            if _coerce_bf16:
                if len(args) >= 2 and args[1] is torch.bfloat16:
                    args = (args[0], torch.float16, *args[2:])
                elif kwargs.get("dtype") is torch.bfloat16:
                    kwargs = dict(kwargs)
                    kwargs["dtype"] = torch.float16
        super().__init__(*args, **kwargs)


class _CompatCudaAutocast(_ORIG_TORCH_AUTOCAST):
    def __init__(
        self,
        enabled: bool = True,
        dtype: torch.dtype = torch.float16,
        cache_enabled: bool = True,
    ) -> None:
        device_type = "cuda" if _is_bypassed() else _target_type
        if not _is_bypassed():
            dtype = _maybe_coerce_dtype(dtype)
        super().__init__(
            device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled
        )


if _ORIG_AMP_GRAD_SCALER is not None:

    class _CompatAmpGradScaler(_ORIG_AMP_GRAD_SCALER):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if not _is_bypassed():
                if args:
                    first = args[0]
                    if isinstance(first, str) and (
                        first == "cuda" or first.startswith("cuda:")
                    ):
                        args = (_target_type, *args[1:])
                else:
                    dev = kwargs.get("device", "cuda")
                    if isinstance(dev, str) and (
                        dev == "cuda" or dev.startswith("cuda:")
                    ):
                        kwargs = dict(kwargs)
                        kwargs["device"] = _target_type
            super().__init__(*args, **kwargs)

    class _CompatCudaGradScaler(_ORIG_AMP_GRAD_SCALER):
        def __init__(
            self,
            init_scale: float = 65536.0,
            growth_factor: float = 2.0,
            backoff_factor: float = 0.5,
            growth_interval: int = 2000,
            enabled: bool = True,
        ) -> None:
            device_type = "cuda" if _is_bypassed() else _target_type
            super().__init__(
                device_type,
                init_scale=init_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
                enabled=enabled,
            )

else:
    _CompatAmpGradScaler = None
    _CompatCudaGradScaler = None


def _remap_autocast_device_type(device_type: Any = "cuda") -> str:
    if not _is_bypassed() and isinstance(device_type, str):
        if device_type == "cuda" or device_type.startswith("cuda:"):
            return _target_type
    return device_type


def _compat_is_autocast_enabled(device_type: str = "cuda") -> bool:
    dt = _remap_autocast_device_type(device_type)
    try:
        return bool(_ORIG_IS_AUTOCAST_ENABLED(dt))
    except TypeError:
        return bool(_ORIG_IS_AUTOCAST_ENABLED())


def _compat_get_autocast_dtype(device_type: str = "cuda") -> torch.dtype:
    dt = _remap_autocast_device_type(device_type)
    return _ORIG_GET_AUTOCAST_DTYPE(dt)


def _compat_set_autocast_enabled(device_type: Any, enabled: Any = None) -> None:
    if enabled is None and isinstance(device_type, bool):
        dt = "cuda" if _is_bypassed() else _target_type
        try:
            _ORIG_SET_AUTOCAST_ENABLED(dt, device_type)
        except TypeError:
            _ORIG_SET_AUTOCAST_ENABLED(device_type)
        return
    dt = _remap_autocast_device_type(device_type)
    _ORIG_SET_AUTOCAST_ENABLED(dt, bool(enabled))


def _compat_set_autocast_dtype(device_type: str, dtype: torch.dtype) -> None:
    dt = _remap_autocast_device_type(device_type)
    _ORIG_SET_AUTOCAST_DTYPE(dt, dtype)


@contextmanager
def _noop_sdp_kernel(**_kwargs: Any):
    yield


def _build_torch_cuda_shims() -> dict[str, Any]:
    pkg = _pkg()

    def _call_pkg(name: str, *args: Any, default: Any = None, **kwargs: Any) -> Any:
        fn = getattr(pkg, name, None)
        if callable(fn):
            return fn(*args, **kwargs)
        return default

    @contextmanager
    def _cuda_device_ctx(device: Any = None):
        ctx_fn = getattr(pkg, "device", None)
        if callable(ctx_fn):
            with ctx_fn(_normalize_cuda_arg_for_ruda(device)):
                yield
        else:
            yield

    @contextmanager
    def _cuda_device_of_ctx(obj: Any):
        ctx_fn = getattr(pkg, "device_of", None)
        if callable(ctx_fn):
            with ctx_fn(obj):
                yield
        else:
            yield

    def _get_arch_list() -> list[str]:
        cap = _call_pkg("get_device_capability", default=(8, 0))
        major, minor = int(cap[0]), int(cap[1])
        current = f"sm_{major}{minor}"
        defaults = ["sm_80", "sm_86", "sm_89", "sm_90"]
        return defaults if current in defaults else [*defaults, current]

    def _seed() -> None:
        _call_pkg("manual_seed", secrets.randbits(63))

    def _seed_all() -> None:
        _call_pkg("manual_seed_all", secrets.randbits(63))

    def _initial_seed() -> int:
        gen = getattr(pkg, "default_generator", None)
        if gen is not None and hasattr(gen, "initial_seed"):
            return int(gen.initial_seed())
        return int(torch.initial_seed())

    base_stream_cls = getattr(pkg, "Stream", None)
    base_event_cls = getattr(pkg, "Event", None)

    if base_stream_cls is not None:

        class CompatCudaStream(base_stream_cls):
            def __init__(
                self, device: Any = None, priority: int = 0, **kwargs: Any
            ) -> None:
                _id = kwargs.pop("_id", None)
                super().__init__(
                    device=_normalize_cuda_arg_for_ruda(device),
                    priority=priority,
                    _id=_id,
                )

            @property
            def cuda_stream(self) -> int:
                c_ext = getattr(pkg, "_C", None)
                if c_ext is not None and hasattr(c_ext, "stream_command"):
                    try:
                        return int(c_ext.stream_command(13, self.stream_id))
                    except Exception:
                        pass
                return int(self.stream_id)

            @property
            def device_index(self) -> int:
                return int(self.device.index or 0)

    else:
        CompatCudaStream = None

    @contextmanager
    def _cuda_stream_ctx(s: Any = None):
        if s is None:
            yield None
            return
        stream_ctx = getattr(pkg, "stream", None)
        if callable(stream_ctx):
            with stream_ctx(s) as active:
                yield active
        else:
            yield s

    shims: dict[str, Any] = {
        "is_available": lambda: bool(_call_pkg("is_available", default=True)),
        "is_initialized": lambda: bool(_call_pkg("is_initialized", default=True)),
        "_lazy_init": lambda: _call_pkg("_lazy_init"),
        "_is_in_bad_fork": lambda: bool(_call_pkg("_is_in_bad_fork", default=False)),
        "device_count": _device_count,
        "current_device": _current_device_index,
        "set_device": lambda device: _call_pkg(
            "set_device", _normalize_cuda_arg_for_ruda(device)
        ),
        "exchange_device": lambda device: _call_pkg(
            "exchange_device", _normalize_cuda_arg_for_ruda(device), default=0
        ),
        "maybe_exchange_device": lambda device: (
            _current_device_index()
            if device is None or (type(device) is int and device < 0)
            else _call_pkg(
                "exchange_device", _normalize_cuda_arg_for_ruda(device), default=0
            )
        ),
        "device": _cuda_device_ctx,
        "device_of": _cuda_device_of_ctx,
        "synchronize": lambda device=None: _call_pkg(
            "synchronize", _normalize_cuda_arg_for_ruda(device)
        ),
        "get_device_name": lambda device=None: _call_pkg(
            "get_device_name",
            _normalize_cuda_arg_for_ruda(device),
            default="RUDA Device 0",
        ),
        "get_device_capability": lambda device=None: _call_pkg(
            "get_device_capability",
            _normalize_cuda_arg_for_ruda(device),
            default=(8, 0),
        ),
        "get_device_properties": lambda device=None: _call_pkg(
            "get_device_properties", _normalize_cuda_arg_for_ruda(device)
        ),
        "get_arch_list": _get_arch_list,
        "is_bf16_supported": lambda including_emulation=False: bool(
            _call_pkg("is_bf16_supported", including_emulation, default=True)
        ),
        "get_amp_supported_dtype": lambda: _call_pkg(
            "get_amp_supported_dtype", default=[torch.float16, torch.bfloat16]
        ),
        "empty_cache": lambda: _call_pkg("empty_cache", default=0),
        "ipc_collect": lambda: None,
        "mem_get_info": lambda device=None: _call_pkg(
            "mem_get_info", _normalize_cuda_arg_for_ruda(device), default=(0, 0)
        ),
        "memory_stats": lambda device=None: _call_pkg(
            "memory_stats", _normalize_cuda_arg_for_ruda(device), default={}
        ),
        "memory_allocated": lambda device=None: int(
            _call_pkg("memory_allocated", _normalize_cuda_arg_for_ruda(device), default=0)
        ),
        "max_memory_allocated": lambda device=None: int(
            _call_pkg(
                "max_memory_allocated", _normalize_cuda_arg_for_ruda(device), default=0
            )
        ),
        "memory_reserved": lambda device=None: int(
            _call_pkg("memory_reserved", _normalize_cuda_arg_for_ruda(device), default=0)
        ),
        "max_memory_reserved": lambda device=None: int(
            _call_pkg(
                "max_memory_reserved", _normalize_cuda_arg_for_ruda(device), default=0
            )
        ),
        "memory_cached": lambda device=None: int(
            _call_pkg("memory_reserved", _normalize_cuda_arg_for_ruda(device), default=0)
        ),
        "max_memory_cached": lambda device=None: int(
            _call_pkg(
                "max_memory_reserved", _normalize_cuda_arg_for_ruda(device), default=0
            )
        ),
        "reset_peak_memory_stats": lambda device=None: _call_pkg(
            "reset_peak_memory_stats", _normalize_cuda_arg_for_ruda(device)
        ),
        "reset_max_memory_allocated": lambda device=None: _call_pkg(
            "reset_peak_memory_stats", _normalize_cuda_arg_for_ruda(device)
        ),
        "reset_max_memory_cached": lambda device=None: _call_pkg(
            "reset_peak_memory_stats", _normalize_cuda_arg_for_ruda(device)
        ),
        "manual_seed": lambda seed: _call_pkg("manual_seed", seed),
        "manual_seed_all": lambda seed: _call_pkg("manual_seed_all", seed),
        "seed": _seed,
        "seed_all": _seed_all,
        "initial_seed": _initial_seed,
        "get_rng_state": lambda device=0: _call_pkg(
            "get_rng_state", _normalize_cuda_arg_for_ruda(device)
        ),
        "set_rng_state": lambda new_state, device=0: _call_pkg(
            "set_rng_state", new_state, _normalize_cuda_arg_for_ruda(device)
        ),
        "get_rng_state_all": lambda: _call_pkg("get_rng_state_all", default=[]),
        "set_rng_state_all": lambda new_states: _call_pkg(
            "set_rng_state_all", new_states
        ),
        "stream": _cuda_stream_ctx,
        "current_stream": lambda device=None: _call_pkg(
            "current_stream", _normalize_cuda_arg_for_ruda(device)
        ),
        "default_stream": lambda device=None: _call_pkg(
            "default_stream", _normalize_cuda_arg_for_ruda(device)
        ),
    }
    if CompatCudaStream is not None:
        shims["Stream"] = CompatCudaStream
    if base_event_cls is not None:
        shims["Event"] = base_event_cls
    return shims


def _disable_transformers_cuda_only_kernels(module: Any) -> None:
    for attr in (
        "is_flash_attn_2_available",
        "is_flash_attn_greater_or_equal_2_10",
        "is_flash_attn_greater_or_equal",
        "is_xformers_available",
    ):
        if hasattr(module, attr):
            original = getattr(module, attr)
            if not getattr(original, "_ruda_cuda_compat_disabled", False):
                _saved_transformers_attrs.append((module, attr, original))

                def _disabled(*_args: Any, **_kwargs: Any) -> bool:
                    return False

                _disabled._ruda_cuda_compat_disabled = True  # type: ignore[attr-defined]
                setattr(module, attr, _disabled)


class _TransformersLoaderWrapper(importlib.abc.Loader):
    def __init__(self, loader: Any) -> None:
        self._loader = loader

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._loader, "create_module"):
            return self._loader.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._loader.exec_module(module)
        if _enabled:
            _disable_transformers_cuda_only_kernels(module)


class _TransformersImportHook(importlib.abc.MetaPathFinder):
    _TARGETS = frozenset(("transformers.utils.import_utils", "transformers.utils"))

    def find_spec(
        self, fullname: str, path: Any, target: Any = None
    ) -> Any:
        if fullname not in self._TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                if not isinstance(spec.loader, _TransformersLoaderWrapper):
                    spec.loader = _TransformersLoaderWrapper(spec.loader)
                return spec
        return None


def _patch_distributed() -> None:
    if not torch.distributed.is_available():
        return
    dist = torch.distributed
    pkg = _pkg()
    reg = getattr(pkg, "register_ruccl_backend", None)
    if callable(reg):
        reg()

    orig_init = dist.init_process_group
    orig_is_nccl = getattr(dist, "is_nccl_available", None)
    _saved_dist_attrs["init_process_group"] = (True, orig_init)
    if orig_is_nccl is not None:
        _saved_dist_attrs["is_nccl_available"] = (True, orig_is_nccl)
        dist.is_nccl_available = lambda: True

    @functools.wraps(orig_init)
    def _compat_init_process_group(
        backend: Any = None, *args: Any, **kwargs: Any
    ) -> Any:
        if not _is_bypassed():
            if backend == "nccl":
                backend = "ruccl"
            elif isinstance(backend, str) and "cuda:nccl" in backend:
                backend = backend.replace("cuda:nccl", f"{_target_type}:ruccl")
            if "device_id" in kwargs and kwargs["device_id"] is not None:
                kwargs = dict(kwargs)
                kwargs["device_id"] = remap_cuda_device(
                    kwargs["device_id"], allow_int=True
                )
        return orig_init(backend, *args, **kwargs)

    dist.init_process_group = _compat_init_process_group


def transfer_to_ruda(
    *,
    patch_is_cuda: bool | None = None,
    enable_triton: bool = False,
    patch_distributed: bool = True,
    disable_cuda_extensions: bool = True,
    shim_ecosystem_extensions: bool = True,
    bridge_cuda_ops: bool = False,
    coerce_bf16_on_pre_ampere: bool | None = None,
    _target_device_type: str = "ruda",
) -> None:
    """Redirect ``torch.cuda`` and ``'cuda'`` device calls onto ``ruda``.

    Parameters
    ----------
    patch_is_cuda:
        When ``True``, ``tensor.is_cuda`` returns ``True`` for ``ruda`` tensors.
        Defaults to ``False`` (unless ``enable_triton=True``) so Python guards do
        not route ``ruda`` tensors into precompiled CUDA-only C++ extensions that
        check ``at::Tensor::is_cuda()`` in C++.
    enable_triton:
        When ``True``, configures ``TRITON_DEFAULT_BACKEND=ruda`` and
        ``RUDA_TRITON_DEVICE=ruda`` and enables ``patch_is_cuda`` by default so
        Triton kernel branches execute through ``ruda_triton`` on ``ruda`` streams.
    patch_distributed:
        When ``True``, registers ``ruccl`` and redirects ``backend="nccl"`` in
        ``torch.distributed.init_process_group`` to ``"ruccl"``.
    disable_cuda_extensions:
        When ``True``, marks Hugging Face ``transformers`` CUDA-only FlashAttention-2
        and xFormers probes unavailable so models select ``scaled_dot_product_attention``
        on ``ruda`` instead of CUDA-only C++ extensions.
    """
    global _enabled, _target_type, _coerce_bf16, _active_options, _transformers_hook
    with _state_lock:
        if _enabled:
            restore_cuda()

        _active_options = {
            "patch_is_cuda": patch_is_cuda,
            "enable_triton": enable_triton,
            "patch_distributed": patch_distributed,
            "disable_cuda_extensions": disable_cuda_extensions,
            "shim_ecosystem_extensions": shim_ecosystem_extensions,
            "bridge_cuda_ops": bridge_cuda_ops,
            "coerce_bf16_on_pre_ampere": coerce_bf16_on_pre_ampere,
            "_target_device_type": _target_device_type,
        }
        _target_type = _target_device_type
        if coerce_bf16_on_pre_ampere is None:
            pkg = _pkg()
            bf16_fn = getattr(pkg, "is_bf16_supported", None)
            _coerce_bf16 = bool(
                _target_type == "ruda" and callable(bf16_fn) and not bf16_fn()
            )
        else:
            _coerce_bf16 = bool(coerce_bf16_on_pre_ampere)
        if patch_is_cuda is None:
            patch_is_cuda = bool(enable_triton)

        torch.device = _CompatDevice  # type: ignore[misc,assignment]
        torch.Generator = _CompatGenerator  # type: ignore[misc,assignment]
        torch.Tensor.cuda = _compat_tensor_cuda  # type: ignore[assignment]
        torch.Tensor.to = _compat_tensor_to  # type: ignore[assignment]
        torch.Tensor.bfloat16 = _compat_tensor_bfloat16  # type: ignore[assignment]
        torch.Tensor.type = _compat_tensor_type  # type: ignore[assignment]
        torch.Tensor.pin_memory = _compat_tensor_pin_memory  # type: ignore[assignment]
        for name, orig_new in _ORIG_TENSOR_NEW.items():
            setattr(torch.Tensor, name, _wrap_tensor_new(orig_new))
        if patch_is_cuda:
            torch.Tensor.is_cuda = property(  # type: ignore[assignment]
                lambda self: self.device.type in (_target_type, "cuda")
            )

        nn.Module.cuda = _compat_module_cuda  # type: ignore[assignment]
        nn.Module.to = _compat_module_to  # type: ignore[assignment]
        nn.Module.bfloat16 = _compat_module_bfloat16  # type: ignore[assignment]
        if _ORIG_MODULE_TO_EMPTY is not None:
            nn.Module.to_empty = _compat_module_to_empty  # type: ignore[assignment]

        for name, orig_fn in _ORIG_FACTORIES.items():
            setattr(torch, name, _wrap_factory(orig_fn))
        if _ORIG_SET_DEFAULT_DEVICE is not None:
            torch.set_default_device = _compat_set_default_device

        torch.load = _compat_load
        if _ORIG_UNTYPED_STORAGE is not None:
            _ORIG_UNTYPED_STORAGE.cuda = _compat_untyped_storage_cuda
        if _ORIG_CUDA_DESERIALIZE is not None:
            torch.serialization._cuda_deserialize = _compat_cuda_deserialize

        torch.autocast = _CompatAutocast  # type: ignore[misc,assignment]
        if _ORIG_AMP_AUTOCAST is not None:
            torch.amp.autocast = _CompatAutocast  # type: ignore[misc,assignment]
        if _ORIG_CUDA_AMP_AUTOCAST is not None:
            torch.cuda.amp.autocast = _CompatCudaAutocast  # type: ignore[misc,assignment]
        if _CompatAmpGradScaler is not None:
            torch.amp.GradScaler = _CompatAmpGradScaler  # type: ignore[misc,assignment]
        if _CompatCudaGradScaler is not None:
            torch.cuda.amp.GradScaler = _CompatCudaGradScaler  # type: ignore[misc,assignment]

        if _ORIG_IS_AUTOCAST_ENABLED is not None:
            torch.is_autocast_enabled = _compat_is_autocast_enabled
        if _ORIG_GET_AUTOCAST_DTYPE is not None:
            torch.get_autocast_dtype = _compat_get_autocast_dtype
        if _ORIG_SET_AUTOCAST_ENABLED is not None:
            torch.set_autocast_enabled = _compat_set_autocast_enabled
        if _ORIG_SET_AUTOCAST_DTYPE is not None:
            torch.set_autocast_dtype = _compat_set_autocast_dtype
        if _ORIG_IS_AUTOCAST_GPU_ENABLED is not None:
            torch.is_autocast_gpu_enabled = lambda: _compat_is_autocast_enabled("cuda")
        if _ORIG_GET_AUTOCAST_GPU_DTYPE is not None:
            torch.get_autocast_gpu_dtype = lambda: _compat_get_autocast_dtype("cuda")
        if _ORIG_SET_AUTOCAST_GPU_DTYPE is not None:
            torch.set_autocast_gpu_dtype = lambda dtype: _compat_set_autocast_dtype(
                "cuda", dtype
            )

        if _ORIG_SDP_KERNEL is not None:
            torch.backends.cuda.sdp_kernel = _noop_sdp_kernel

        _saved_torch_cuda_attrs.clear()
        for attr, shim in _build_torch_cuda_shims().items():
            had_attr = hasattr(torch.cuda, attr)
            _saved_torch_cuda_attrs[attr] = (
                had_attr,
                getattr(torch.cuda, attr, None) if had_attr else None,
            )
            setattr(torch.cuda, attr, shim)

        _saved_dist_attrs.clear()
        if patch_distributed:
            _patch_distributed()

        _saved_transformers_attrs.clear()
        if disable_cuda_extensions:
            for mod_name in ("transformers.utils.import_utils", "transformers.utils"):
                mod = sys.modules.get(mod_name)
                if mod is not None:
                    _disable_transformers_cuda_only_kernels(mod)
            _transformers_hook = _TransformersImportHook()
            sys.meta_path.insert(0, _transformers_hook)

        if shim_ecosystem_extensions:
            from .ext_bridge import install_ecosystem_shims
            install_ecosystem_shims(override=True)

        if bridge_cuda_ops:
            from .ext_bridge import enable_cuda_op_bridge
            enable_cuda_op_bridge()

        _saved_env.clear()
        if enable_triton:
            for key, value in (
                ("TRITON_DEFAULT_BACKEND", "ruda"),
                ("RUDA_TRITON_DEVICE", _target_type),
            ):
                _saved_env[key] = os.environ.get(key)
                os.environ[key] = value

        _enabled = True


def restore_cuda() -> None:
    """Restore all PyTorch attributes modified by :func:`transfer_to_ruda`."""
    global _enabled, _coerce_bf16, _active_options, _transformers_hook
    with _state_lock:
        if not _enabled:
            return
        _enabled = False
        _coerce_bf16 = False
        _active_options = None

        torch.device = _ORIG_TORCH_DEVICE  # type: ignore[misc,assignment]
        torch.Generator = _ORIG_TORCH_GENERATOR  # type: ignore[misc,assignment]
        torch.Tensor.cuda = _ORIG_TENSOR_CUDA  # type: ignore[assignment]
        torch.Tensor.to = _ORIG_TENSOR_TO  # type: ignore[assignment]
        torch.Tensor.bfloat16 = _ORIG_TENSOR_BFLOAT16  # type: ignore[assignment]
        torch.Tensor.type = _ORIG_TENSOR_TYPE  # type: ignore[assignment]
        torch.Tensor.pin_memory = _ORIG_TENSOR_PIN_MEMORY  # type: ignore[assignment]
        for name, orig_new in _ORIG_TENSOR_NEW.items():
            setattr(torch.Tensor, name, orig_new)
        if "is_cuda" in torch.Tensor.__dict__:
            if _ORIG_HAS_OWN_TENSOR_IS_CUDA:
                torch.Tensor.is_cuda = _ORIG_TENSOR_IS_CUDA  # type: ignore[assignment]
            else:
                delattr(torch.Tensor, "is_cuda")

        nn.Module.cuda = _ORIG_MODULE_CUDA  # type: ignore[assignment]
        nn.Module.to = _ORIG_MODULE_TO  # type: ignore[assignment]
        nn.Module.bfloat16 = _ORIG_MODULE_BFLOAT16  # type: ignore[assignment]
        if _ORIG_MODULE_TO_EMPTY is not None:
            nn.Module.to_empty = _ORIG_MODULE_TO_EMPTY  # type: ignore[assignment]

        for name, orig_fn in _ORIG_FACTORIES.items():
            setattr(torch, name, orig_fn)
        if _ORIG_SET_DEFAULT_DEVICE is not None:
            torch.set_default_device = _ORIG_SET_DEFAULT_DEVICE

        torch.load = _ORIG_LOAD
        if _ORIG_UNTYPED_STORAGE is not None and _ORIG_UNTYPED_STORAGE_CUDA is not None:
            _ORIG_UNTYPED_STORAGE.cuda = _ORIG_UNTYPED_STORAGE_CUDA
        if _ORIG_CUDA_DESERIALIZE is not None:
            torch.serialization._cuda_deserialize = _ORIG_CUDA_DESERIALIZE

        torch.autocast = _ORIG_TORCH_AUTOCAST  # type: ignore[misc,assignment]
        if _ORIG_AMP_AUTOCAST is not None:
            torch.amp.autocast = _ORIG_AMP_AUTOCAST  # type: ignore[misc,assignment]
        if _ORIG_CUDA_AMP_AUTOCAST is not None:
            torch.cuda.amp.autocast = _ORIG_CUDA_AMP_AUTOCAST  # type: ignore[misc,assignment]
        if _ORIG_AMP_GRAD_SCALER is not None:
            torch.amp.GradScaler = _ORIG_AMP_GRAD_SCALER  # type: ignore[misc,assignment]
        if _ORIG_CUDA_AMP_GRAD_SCALER is not None:
            torch.cuda.amp.GradScaler = _ORIG_CUDA_AMP_GRAD_SCALER  # type: ignore[misc,assignment]

        if _ORIG_IS_AUTOCAST_ENABLED is not None:
            torch.is_autocast_enabled = _ORIG_IS_AUTOCAST_ENABLED
        if _ORIG_GET_AUTOCAST_DTYPE is not None:
            torch.get_autocast_dtype = _ORIG_GET_AUTOCAST_DTYPE
        if _ORIG_SET_AUTOCAST_ENABLED is not None:
            torch.set_autocast_enabled = _ORIG_SET_AUTOCAST_ENABLED
        if _ORIG_SET_AUTOCAST_DTYPE is not None:
            torch.set_autocast_dtype = _ORIG_SET_AUTOCAST_DTYPE
        if _ORIG_IS_AUTOCAST_GPU_ENABLED is not None:
            torch.is_autocast_gpu_enabled = _ORIG_IS_AUTOCAST_GPU_ENABLED
        if _ORIG_GET_AUTOCAST_GPU_DTYPE is not None:
            torch.get_autocast_gpu_dtype = _ORIG_GET_AUTOCAST_GPU_DTYPE
        if _ORIG_SET_AUTOCAST_GPU_DTYPE is not None:
            torch.set_autocast_gpu_dtype = _ORIG_SET_AUTOCAST_GPU_DTYPE

        if _ORIG_SDP_KERNEL is not None:
            torch.backends.cuda.sdp_kernel = _ORIG_SDP_KERNEL

        for attr, (had_attr, orig_val) in _saved_torch_cuda_attrs.items():
            if had_attr:
                setattr(torch.cuda, attr, orig_val)
            elif hasattr(torch.cuda, attr):
                delattr(torch.cuda, attr)
        _saved_torch_cuda_attrs.clear()

        if torch.distributed.is_available():
            for attr, (had_attr, orig_val) in _saved_dist_attrs.items():
                if had_attr:
                    setattr(torch.distributed, attr, orig_val)
        _saved_dist_attrs.clear()

        if _transformers_hook is not None:
            try:
                sys.meta_path.remove(_transformers_hook)
            except ValueError:
                pass
            _transformers_hook = None
        for mod, attr, orig_val in reversed(_saved_transformers_attrs):
            setattr(mod, attr, orig_val)
        _saved_transformers_attrs.clear()

        from .ext_bridge import (
            disable_cuda_op_bridge,
            is_cuda_op_bridge_enabled,
            is_ecosystem_shims_installed,
            uninstall_ecosystem_shims,
        )
        if is_cuda_op_bridge_enabled():
            disable_cuda_op_bridge()
        if is_ecosystem_shims_installed():
            uninstall_ecosystem_shims()

        for key, prev in _saved_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev

        _saved_env.clear()


@contextmanager
def cuda_compat(**kwargs: Any):
    """Context manager that activates :func:`transfer_to_ruda` and restores on exit."""
    prev_options = dict(_active_options) if _active_options is not None else None
    transfer_to_ruda(**kwargs)
    try:
        yield
    finally:
        restore_cuda()
        if prev_options is not None:
            transfer_to_ruda(**prev_options)
