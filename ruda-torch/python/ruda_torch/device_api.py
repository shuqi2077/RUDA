"""PyTorch-compatible device management and hardware introspection APIs for ``torch.ruda``."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import sys
import threading
from typing import Any

import torch


@dataclass(frozen=True)
class RudaDeviceProperties:
    """Hardware properties matching ``torch.cuda._CudaDeviceProperties`` fields."""

    name: str
    major: int
    minor: int
    total_memory: int
    multi_processor_count: int
    is_integrated: int = 0
    is_multi_gpu_board: int = 0
    warp_size: int = 32


_tls = threading.local()
_stats_lock = threading.Lock()
_peak_workspace_bytes = 0
_cuda_driver_lock = threading.Lock()
_cuda_driver_handle: Any = False
_props_cache: dict[int, RudaDeviceProperties] = {}


def _load_cuda_driver():
    global _cuda_driver_handle
    with _cuda_driver_lock:
        if _cuda_driver_handle is not False:
            return _cuda_driver_handle
        candidates = (
            ("nvcuda.dll",)
            if sys.platform == "win32"
            else ("libcuda.so.1", "libcuda.so")
        )
        for lib_name in candidates:
            try:
                drv = (
                    ctypes.WinDLL(lib_name)
                    if sys.platform == "win32"
                    else ctypes.CDLL(lib_name)
                )
                drv.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
                drv.cuDeviceGet.restype = ctypes.c_int
                drv.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
                drv.cuDeviceGetName.restype = ctypes.c_int
                drv.cuDeviceGetAttribute.argtypes = [
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                drv.cuDeviceGetAttribute.restype = ctypes.c_int
                if hasattr(drv, "cuDeviceTotalMem_v2"):
                    drv.cuDeviceTotalMem_v2.argtypes = [
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.c_int,
                    ]
                    drv.cuDeviceTotalMem_v2.restype = ctypes.c_int
                if hasattr(drv, "cuMemGetInfo_v2"):
                    drv.cuMemGetInfo_v2.argtypes = [
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_size_t),
                    ]
                    drv.cuMemGetInfo_v2.restype = ctypes.c_int
                _cuda_driver_handle = drv
                return drv
            except OSError:
                continue
        _cuda_driver_handle = None
        return None


def query_device_count(c_ext: Any = None) -> int:
    if c_ext is not None and hasattr(c_ext, "device_count"):
        count = int(c_ext.device_count())
        return max(count, 1)
    return 1


def normalize_device_index(
    device: Any = None,
    *,
    allow_none: bool = True,
    count: int = 1,
) -> int:
    """Resolve ``None``, ``int``, ``'ruda'``, ``'ruda:i'``, or ``torch.device`` to a validated index."""
    if device is None:
        if not allow_none:
            raise ValueError("device index must not be None")
        return get_current_device(count=count)
    if type(device) is int:
        index = device
    elif isinstance(device, (str, torch.device)):
        parsed = torch.device(device) if isinstance(device, str) else device
        if parsed.type != "ruda":
            raise ValueError(f"expected a 'ruda' device, got {parsed!r}")
        index = get_current_device(count=count) if parsed.index is None else int(parsed.index)
    else:
        raise TypeError(f"unsupported device specification: {device!r}")

    if not (0 <= index < count):
        if count == 1:
            raise ValueError(f"RUDA currently exposes only ruda:0 (got index {index})")
        raise ValueError(f"RUDA device index {index} out of range 0..{count - 1}")
    return index


def get_current_device(*, count: int = 1) -> int:
    idx = getattr(_tls, "current_device", 0)
    if not (0 <= idx < count):
        idx = 0
        _tls.current_device = 0
    return idx


def set_current_device(device: Any, *, count: int = 1, c_ext: Any = None) -> int:
    index = normalize_device_index(device, allow_none=False, count=count)
    _tls.current_device = index
    if c_ext is not None and hasattr(c_ext, "set_device"):
        c_ext.set_device(index)
    return index


def exchange_current_device(device: Any, *, count: int = 1, c_ext: Any = None) -> int:
    previous = get_current_device(count=count)
    set_current_device(device, count=count, c_ext=c_ext)
    return previous


@contextmanager
def device_context(device: Any = None, *, count: int = 1, c_ext: Any = None):
    if device is None:
        yield
        return
    previous = get_current_device(count=count)
    set_current_device(device, count=count, c_ext=c_ext)
    try:
        yield
    finally:
        set_current_device(previous, count=count, c_ext=c_ext)


@contextmanager
def device_of_context(obj: Any, *, count: int = 1, c_ext: Any = None):
    dev = getattr(obj, "device", None)
    if isinstance(dev, torch.device) and dev.type == "ruda":
        with device_context(dev, count=count, c_ext=c_ext):
            yield
    else:
        yield


def _query_cuda_properties(index: int) -> RudaDeviceProperties | None:
    drv = _load_cuda_driver()
    if drv is None:
        return None
    cu_dev = ctypes.c_int(0)
    if drv.cuDeviceGet(ctypes.byref(cu_dev), index) != 0:
        return None
    raw_name = ctypes.create_string_buffer(256)
    if drv.cuDeviceGetName(raw_name, 256, cu_dev.value) != 0:
        name = f"RUDA Device {index}"
    else:
        name = raw_name.value.decode("utf-8", errors="replace")

    def _attr(attr_id: int, default: int) -> int:
        out = ctypes.c_int(0)
        if drv.cuDeviceGetAttribute(ctypes.byref(out), attr_id, cu_dev.value) == 0:
            return int(out.value)
        return default

    # CUDA driver attribute constants:
    # 16 = MULTIPROCESSOR_COUNT, 10 = WARP_SIZE, 75 = COMPUTE_CAPABILITY_MAJOR, 76 = COMPUTE_CAPABILITY_MINOR
    major = _attr(75, 8)
    minor = _attr(76, 0)
    sm_count = _attr(16, 1)
    warp_size = _attr(10, 32)
    total_mem = ctypes.c_size_t(0)
    if hasattr(drv, "cuDeviceTotalMem_v2"):
        drv.cuDeviceTotalMem_v2(ctypes.byref(total_mem), cu_dev.value)
    return RudaDeviceProperties(
        name=name,
        major=major,
        minor=minor,
        total_memory=int(total_mem.value),
        multi_processor_count=sm_count,
        warp_size=warp_size,
    )


def get_device_properties_for(index: int) -> RudaDeviceProperties:
    cached = _props_cache.get(index)
    if cached is not None:
        return cached
    queried = _query_cuda_properties(index)
    if queried is None:
        queried = RudaDeviceProperties(
            name=f"RUDA Virtual Device {index}",
            major=9,
            minor=0,
            total_memory=0,
            multi_processor_count=1,
        )
    _props_cache[index] = queried
    return queried


def mem_get_info_for(index: int) -> tuple[int, int]:
    drv = _load_cuda_driver()
    if drv is not None and hasattr(drv, "cuMemGetInfo_v2"):
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        if drv.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
            return int(free_b.value), int(total_b.value)
    props = get_device_properties_for(index)
    return props.total_memory, props.total_memory


def compute_memory_stats(stats_fn=None) -> dict[str, int]:
    global _peak_workspace_bytes
    raw = stats_fn() if callable(stats_fn) else {}
    workspace = int(raw.get("addmm_workspace_bytes_total", 0)) + int(
        raw.get("paged_workspace_bytes_total", 0)
    ) + int(raw.get("paged_backward_history_workspace_bytes_total", 0)) + int(
        raw.get("paged_backward_ordered_workspace_bytes_total", 0)
    )
    allocated = int(raw.get("allocated_bytes.all.current", 0))
    reserved = int(raw.get("reserved_bytes.all.current", allocated))
    with _stats_lock:
        if workspace > _peak_workspace_bytes:
            _peak_workspace_bytes = workspace
        peak_ws = _peak_workspace_bytes
    return {
        "allocated_bytes.all.current": allocated,
        "allocated_bytes.all.peak": max(allocated, int(raw.get("allocated_bytes.all.peak", 0))),
        "reserved_bytes.all.current": reserved,
        "reserved_bytes.all.peak": max(reserved, int(raw.get("reserved_bytes.all.peak", 0))),
        "workspace_bytes.cumulative": workspace,
        "workspace_bytes.peak_observed": peak_ws,
        "host_to_device_bytes": int(raw.get("host_to_device_bytes", 0)),
        "device_to_host_bytes": int(raw.get("device_to_host_bytes", 0)),
    }


def reset_peak_stats(c_ext: Any = None) -> None:
    global _peak_workspace_bytes
    with _stats_lock:
        _peak_workspace_bytes = 0
    if c_ext is not None and hasattr(c_ext, "reset_peak_memory_stats"):
        c_ext.reset_peak_memory_stats()
