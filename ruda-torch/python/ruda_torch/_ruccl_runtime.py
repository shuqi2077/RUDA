"""Device-agnostic runtime helpers for ruCCL transports on ``ruda`` and ``cuda`` tensors.

Allows ``ProcessGroupRuCCL``, ``RucclTransport``, ``UcxTransport``, and
``ReplicaGroup(transport='ruccl')`` to execute directly on native ``ruda``
tensors and streams without initializing ``torch.cuda``.
"""

from __future__ import annotations

from contextlib import contextmanager
import sys
from typing import Any

import torch


def resolve_ruda_package(package_name: str | None = None) -> Any | None:
    candidates = []
    if package_name:
        candidates.append(package_name)
    candidates.append("ruda_torch")
    for name in candidates:
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "current_device") and hasattr(mod, "Stream"):
            return mod
    return None


def ruda_logical_and_physical(
    device: Any = None,
    *,
    package_name: str | None = None,
) -> tuple[int, int]:
    pkg = resolve_ruda_package(package_name)
    if pkg is None:
        idx = 0 if device is None else int(torch.device(device).index or 0)
        return idx, idx
    logical = int(pkg._normalize_device_index(device))
    if hasattr(pkg, "_physical_cuda_ordinal"):
        physical = int(pkg._physical_cuda_ordinal(logical))
    else:
        physical = logical
    return logical, physical


def find_ruda_index_for_physical(
    physical_cuda_ordinal: int,
    *,
    package_name: str | None = None,
) -> int | None:
    pkg = resolve_ruda_package(package_name)
    if pkg is None:
        return None
    count = int(pkg.device_count()) if hasattr(pkg, "device_count") else 1
    for idx in range(count):
        _, phys = ruda_logical_and_physical(idx, package_name=package_name)
        if phys == int(physical_cuda_ordinal):
            return idx
    return None


def select_default_gpu_runtime(
    device: Any = None,
    *,
    package_name: str | None = None,
) -> tuple[str, int, int]:
    """Return ``(device_type, logical_index, physical_cuda_ordinal)`` without forcing ``torch.cuda`` init."""
    pkg = resolve_ruda_package(package_name)
    if device is not None:
        if isinstance(device, (str, torch.device)):
            parsed = torch.device(device) if isinstance(device, str) else device
            if parsed.type == "ruda":
                logical, physical = ruda_logical_and_physical(parsed, package_name=package_name)
                return "ruda", logical, physical
            if parsed.type == "cuda":
                idx = torch.cuda.current_device() if parsed.index is None else int(parsed.index)
                return "cuda", idx, idx
            raise ValueError(f"unsupported ruCCL device {parsed!r}; expected 'ruda' or 'cuda'")
        if type(device) is int:
            if pkg is not None and (not torch.cuda.is_available() or not torch.cuda.is_initialized()):
                matched = find_ruda_index_for_physical(device, package_name=package_name)
                if matched is not None:
                    return "ruda", matched, int(device)
                logical, physical = ruda_logical_and_physical(device, package_name=package_name)
                return "ruda", logical, physical
            return "cuda", int(device), int(device)
        raise TypeError(f"unsupported device specification: {device!r}")

    if pkg is not None:
        cuda_ready = torch.cuda.is_available() and torch.cuda.is_initialized()
        prefer = os_prefer_device()
        if prefer == "ruda" or (prefer != "cuda" and not cuda_ready):
            logical, physical = ruda_logical_and_physical(None, package_name=package_name)
            return "ruda", logical, physical
        if prefer != "cuda" and cuda_ready:
            logical, physical = ruda_logical_and_physical(None, package_name=package_name)
            if physical == torch.cuda.current_device():
                return "ruda", logical, physical

    if torch.cuda.is_available():
        idx = int(torch.cuda.current_device())
        return "cuda", idx, idx

    if pkg is not None:
        logical, physical = ruda_logical_and_physical(None, package_name=package_name)
        return "ruda", logical, physical

    raise RuntimeError("ruCCL requires an active RUDA runtime or an available CUDA device")


def os_prefer_device() -> str:
    import os
    return os.environ.get("RUCCL_TORCH_DEVICE_TYPE", "").strip().lower()


def tensor_physical_cuda_ordinal(
    tensor: torch.Tensor,
    *,
    package_name: str | None = None,
) -> int:
    if tensor.device.type == "cuda":
        return int(torch.cuda.current_device() if tensor.device.index is None else tensor.device.index)
    if tensor.device.type == "ruda":
        _, physical = ruda_logical_and_physical(tensor.device, package_name=package_name)
        return physical
    raise ValueError(f"expected a 'ruda' or 'cuda' tensor, got {tensor.device!r}")


def is_valid_rank_gpu_tensor(
    tensor: torch.Tensor,
    expected_physical_cuda_ordinal: int,
    *,
    package_name: str | None = None,
) -> bool:
    if tensor.device.type not in ("ruda", "cuda") or not tensor.is_contiguous():
        return False
    return tensor_physical_cuda_ordinal(tensor, package_name=package_name) == int(
        expected_physical_cuda_ordinal
    )


def synchronize_tensor_stream(
    tensor: torch.Tensor,
    *,
    fallback_cuda_ordinal: int | None = None,
    package_name: str | None = None,
) -> None:
    if tensor.device.type == "ruda":
        pkg = resolve_ruda_package(package_name)
        if pkg is not None:
            logical, _ = ruda_logical_and_physical(tensor.device, package_name=package_name)
            pkg.current_stream(logical).synchronize()
            return
    idx = tensor.device.index if tensor.device.index is not None else fallback_cuda_ordinal
    torch.cuda.current_stream(idx).synchronize()


def synchronize_gpu_device(
    physical_cuda_ordinal: int,
    *,
    ruda_index: int | None = None,
    tensor: torch.Tensor | None = None,
    package_name: str | None = None,
) -> None:
    pkg = resolve_ruda_package(package_name)
    if tensor is not None and tensor.device.type == "ruda" and pkg is not None:
        logical, _ = ruda_logical_and_physical(tensor.device, package_name=package_name)
        pkg.synchronize(logical)
        return
    if tensor is None and ruda_index is not None and pkg is not None:
        pkg.synchronize(ruda_index)
        return
    if tensor is None and pkg is not None and (not torch.cuda.is_available() or not torch.cuda.is_initialized()):
        matched = find_ruda_index_for_physical(physical_cuda_ordinal, package_name=package_name)
        if matched is not None:
            pkg.synchronize(matched)
            return
    torch.cuda.synchronize(physical_cuda_ordinal)


def allocate_gpu_marker(
    physical_cuda_ordinal: int,
    *,
    numel: int = 1,
    dtype: torch.dtype = torch.uint8,
    ruda_index: int | None = None,
    package_name: str | None = None,
) -> torch.Tensor:
    pkg = resolve_ruda_package(package_name)
    if pkg is not None:
        idx = ruda_index
        if idx is None and (not torch.cuda.is_available() or not torch.cuda.is_initialized()):
            idx = find_ruda_index_for_physical(physical_cuda_ordinal, package_name=package_name)
        if idx is not None:
            return torch.empty(numel, dtype=dtype, device=torch.device("ruda", int(idx)))
    return torch.empty(numel, dtype=dtype, device=torch.device("cuda", int(physical_cuda_ordinal)))


def create_runtime_stream(
    device_type: str,
    logical_index: int,
    physical_cuda_ordinal: int,
    *,
    package_name: str | None = None,
) -> Any:
    if device_type == "ruda":
        pkg = resolve_ruda_package(package_name)
        if pkg is None:
            raise RuntimeError("RUDA runtime package is not loaded")
        return pkg.Stream(device=logical_index)
    return torch.cuda.Stream(device=physical_cuda_ordinal)


def record_tensor_stream_event(
    tensor: torch.Tensor,
    *,
    fallback_cuda_ordinal: int | None = None,
    package_name: str | None = None,
) -> Any:
    if tensor.device.type == "ruda":
        pkg = resolve_ruda_package(package_name)
        if pkg is None:
            raise RuntimeError("RUDA runtime package is not loaded")
        logical, _ = ruda_logical_and_physical(tensor.device, package_name=package_name)
        return pkg.current_stream(logical).record_event()
    idx = tensor.device.index if tensor.device.index is not None else fallback_cuda_ordinal
    return torch.cuda.current_stream(idx).record_event()


@contextmanager
def runtime_stream_context(
    device_type: str,
    logical_index: int,
    physical_cuda_ordinal: int,
    stream_obj: Any,
    *,
    package_name: str | None = None,
):
    if device_type == "ruda":
        pkg = resolve_ruda_package(package_name)
        if pkg is None:
            raise RuntimeError("RUDA runtime package is not loaded")
        with pkg.device(logical_index), torch.no_grad(), pkg.stream(stream_obj):
            yield
    else:
        with torch.cuda.device(physical_cuda_ordinal), torch.no_grad(), torch.cuda.stream(stream_obj):
            yield


def resolve_ruccl_c10d_backend(group: Any, *, package_name: str | None = None) -> Any:
    if hasattr(group, "gather_metadata"):
        return group
    pkg = resolve_ruda_package(package_name)
    if pkg is not None:
        logical, _ = ruda_logical_and_physical(None, package_name=package_name)
        try:
            backend = group._get_backend(torch.device("ruda", logical))
            if backend is not None and hasattr(backend, "gather_metadata"):
                return backend
        except Exception:
            pass
    if torch.cuda.is_available():
        backend = group._get_backend(torch.device("cuda", torch.cuda.current_device()))
        if backend is not None and hasattr(backend, "gather_metadata"):
            return backend
    raise RuntimeError("unable to locate ProcessGroupRuCCL backend on the provided process group")
