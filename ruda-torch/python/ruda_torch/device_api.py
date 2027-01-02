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
_hip_driver_lock = threading.Lock()
_hip_driver_handle: Any = False
_props_cache: dict[tuple[str, int], RudaDeviceProperties] = {}
_active_backend_kind: str = "cuda"


def set_active_backend_kind(kind: str) -> None:
    global _active_backend_kind
    _active_backend_kind = kind.strip().lower() or "cuda"


def get_active_backend_kind() -> str:
    return _active_backend_kind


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


def _parse_device_type_and_index(device: Any) -> tuple[str, int | None]:
    if isinstance(device, str):
        text = device.strip()
        if text == "ruda":
            return ("ruda", None)
        if text.startswith("ruda:"):
            suffix = text[5:]
            if not suffix or not (
                suffix.isdigit() or (suffix[0] == "-" and suffix[1:].isdigit())
            ):
                raise ValueError(f"invalid RUDA device string: {device!r}")
            return ("ruda", int(suffix))
        parsed = torch.device(text)
        return (parsed.type, parsed.index)
    if isinstance(device, torch.device) or (
        hasattr(device, "type") and hasattr(device, "index")
    ):
        return (str(device.type), None if device.index is None else int(device.index))
    raise TypeError(f"unsupported device specification: {device!r}")


def is_valid_ruda_tensor_device(device: Any, c_ext: Any = None) -> bool:
    """Return True if ``device`` is a valid ``ruda`` or ``ruda:i`` device for ``c_ext``."""
    try:
        dev_type, dev_idx = _parse_device_type_and_index(device)
    except (TypeError, ValueError, RuntimeError):
        return False
    if dev_type != "ruda":
        return False
    if dev_idx is None:
        return True
    return 0 <= int(dev_idx) < query_device_count(c_ext)


def physical_cuda_ordinal_for(index: int, *, c_ext: Any = None) -> int:
    """Map logical ``ruda:index`` to its underlying physical CUDA ordinal."""
    if c_ext is not None and hasattr(c_ext, "physical_cuda_ordinal"):
        return int(c_ext.physical_cuda_ordinal(int(index)))
    return int(index)


def normalize_device_index(
    device: Any = None,
    *,
    allow_none: bool = True,
    count: int = 1,
    c_ext: Any = None,
) -> int:
    """Resolve ``None``, ``int``, ``'ruda'``, ``'ruda:i'``, or ``torch.device`` to a validated index."""
    if device is None:
        if not allow_none:
            raise ValueError("device index must not be None")
        return get_current_device(count=count, c_ext=c_ext)
    if type(device) is int:
        index = device
    else:
        dev_type, dev_idx = _parse_device_type_and_index(device)
        if dev_type != "ruda":
            raise ValueError(f"expected a ruda device, got {device!r}")
        index = get_current_device(count=count, c_ext=c_ext) if dev_idx is None else int(dev_idx)

    if not (0 <= index < count):
        if count == 1:
            raise ValueError(f"RUDA currently exposes only ruda:0 (got index {index})")
        raise ValueError(f"RUDA device index {index} out of range 0..{count - 1}")
    return index


def get_current_device(*, count: int = 1, c_ext: Any = None) -> int:
    if c_ext is not None and hasattr(c_ext, "current_device"):
        idx = int(c_ext.current_device())
        _tls.current_device = idx
    else:
        idx = getattr(_tls, "current_device", 0)
    if not (0 <= idx < count):
        idx = 0
        _tls.current_device = 0
    return idx


def set_current_device(device: Any, *, count: int = 1, c_ext: Any = None) -> int:
    index = normalize_device_index(device, allow_none=False, count=count, c_ext=c_ext)
    _tls.current_device = index
    if c_ext is not None and hasattr(c_ext, "set_device"):
        c_ext.set_device(index)
    return index


def exchange_current_device(device: Any, *, count: int = 1, c_ext: Any = None) -> int:
    index = normalize_device_index(device, allow_none=False, count=count, c_ext=c_ext)
    if c_ext is not None and hasattr(c_ext, "exchange_device"):
        previous = int(c_ext.exchange_device(index))
        _tls.current_device = index
        return previous
    previous = get_current_device(count=count, c_ext=c_ext)
    set_current_device(index, count=count, c_ext=c_ext)
    return previous


@contextmanager
def device_context(device: Any = None, *, count: int = 1, c_ext: Any = None):
    if device is None:
        yield
        return
    previous = exchange_current_device(device, count=count, c_ext=c_ext)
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


def _load_hip_driver():
    global _hip_driver_handle
    with _hip_driver_lock:
        if _hip_driver_handle is not False:
            return _hip_driver_handle
        candidates = (
            ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll")
            if sys.platform == "win32"
            else ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so")
        )
        for lib_name in candidates:
            try:
                drv = ctypes.CDLL(lib_name)
                drv.hipMemGetInfo.argtypes = [
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                drv.hipMemGetInfo.restype = ctypes.c_int
                _hip_driver_handle = drv
                return drv
            except OSError:
                continue
        _hip_driver_handle = None
        return None


def get_device_properties_for(
    index: int,
    *,
    physical_index: int | None = None,
    backend: str | None = None,
) -> RudaDeviceProperties:
    kind = (backend or _active_backend_kind or "cuda").strip().lower()
    hw_index = int(index) if physical_index is None else int(physical_index)
    cache_key = (kind, hw_index)
    cached = _props_cache.get(cache_key)
    if cached is not None:
        return cached

    queried: RudaDeviceProperties | None = None
    if kind == "cuda":
        queried = _query_cuda_properties(hw_index)
    elif kind in ("rocm", "hip"):
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        drv = _load_hip_driver()
        if drv is not None:
            drv.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
        queried = RudaDeviceProperties(
            name=f"RUDA ROCm Device {hw_index}",
            major=9,
            minor=4,
            total_memory=int(total_b.value),
            multi_processor_count=1,
            warp_size=64,
        )
    elif kind == "metal":
        queried = RudaDeviceProperties(
            name=f"RUDA Apple Metal Device {hw_index}",
            major=9,
            minor=0,
            total_memory=0,
            multi_processor_count=1,
            is_integrated=1,
            warp_size=32,
        )
    elif kind in ("ascend", "cann"):
        queried = RudaDeviceProperties(
            name=f"RUDA Ascend NPU {hw_index}",
            major=9,
            minor=0,
            total_memory=0,
            multi_processor_count=1,
            warp_size=32,
        )
    elif kind == "cpu":
        import os as _os
        queried = RudaDeviceProperties(
            name="RUDA Native CPU",
            major=9,
            minor=0,
            total_memory=0,
            multi_processor_count=max(1, _os.cpu_count() or 1),
            is_integrated=1,
            warp_size=1,
        )
    elif kind == "wgpu":
        queried = RudaDeviceProperties(
            name=f"RUDA WebGPU Device {hw_index}",
            major=8,
            minor=0,
            total_memory=0,
            multi_processor_count=1,
            warp_size=32,
        )

    if queried is None:
        queried = RudaDeviceProperties(
            name=f"RUDA {kind.upper()} Device {index}",
            major=9,
            minor=0,
            total_memory=0,
            multi_processor_count=1,
        )
    _props_cache[cache_key] = queried
    return queried


def mem_get_info_for(
    index: int,
    *,
    physical_index: int | None = None,
    backend: str | None = None,
) -> tuple[int, int]:
    kind = (backend or _active_backend_kind or "cuda").strip().lower()
    if kind == "cuda":
        drv = _load_cuda_driver()
        if drv is not None and hasattr(drv, "cuMemGetInfo_v2"):
            free_b = ctypes.c_size_t(0)
            total_b = ctypes.c_size_t(0)
            if drv.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
                return int(free_b.value), int(total_b.value)
    elif kind in ("rocm", "hip"):
        drv = _load_hip_driver()
        if drv is not None:
            free_b = ctypes.c_size_t(0)
            total_b = ctypes.c_size_t(0)
            if drv.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)) == 0:
                return int(free_b.value), int(total_b.value)
    props = get_device_properties_for(index, physical_index=physical_index, backend=kind)
    return props.total_memory, props.total_memory


def compute_memory_stats(
    stats_fn=None,
    *,
    c_ext: Any = None,
    device: int = 0,
) -> dict[str, int]:
    global _peak_workspace_bytes
    raw = stats_fn() if callable(stats_fn) else {}
    workspace = int(raw.get("addmm_workspace_bytes_total", 0)) + int(
        raw.get("paged_workspace_bytes_total", 0)
    ) + int(raw.get("paged_backward_history_workspace_bytes_total", 0)) + int(
        raw.get("paged_backward_ordered_workspace_bytes_total", 0)
    )
    alloc_cur = 0
    alloc_peak = 0
    res_cur = 0
    res_peak = 0
    alloc_calls = int(raw.get("allocation.all.calls", 0))
    cache_hits = int(raw.get("cache.all.hits", 0))
    cached_free = int(raw.get("inactive_split_bytes.all.current", 0))
    if c_ext is not None and hasattr(c_ext, "memory_stat"):
        dev = int(device)
        alloc_cur = int(c_ext.memory_stat(dev, 0))
        alloc_peak = int(c_ext.memory_stat(dev, 1))
        res_cur = int(c_ext.memory_stat(dev, 2))
        res_peak = int(c_ext.memory_stat(dev, 3))
        alloc_calls = max(alloc_calls, int(c_ext.memory_stat(dev, 4)))
        cache_hits = max(cache_hits, int(c_ext.memory_stat(dev, 5)))
        cached_free = max(cached_free, int(c_ext.memory_stat(dev, 6)))
    allocated = max(alloc_cur, int(raw.get("allocated_bytes.all.current", 0)))
    allocated_peak = max(allocated, alloc_peak, int(raw.get("allocated_bytes.all.peak", 0)))
    reserved = max(res_cur, int(raw.get("reserved_bytes.all.current", allocated)))
    reserved_peak = max(reserved, res_peak, int(raw.get("reserved_bytes.all.peak", 0)))
    with _stats_lock:
        if workspace > _peak_workspace_bytes:
            _peak_workspace_bytes = workspace
        peak_ws = _peak_workspace_bytes
    return {
        "allocated_bytes.all.current": allocated,
        "allocated_bytes.all.peak": allocated_peak,
        "reserved_bytes.all.current": reserved,
        "reserved_bytes.all.peak": reserved_peak,
        "active_bytes.all.current": allocated,
        "active_bytes.all.peak": allocated_peak,
        "inactive_split_bytes.all.current": cached_free,
        "allocation.all.calls": alloc_calls,
        "cache.all.hits": cache_hits,
        "workspace_bytes.cumulative": workspace,
        "workspace_bytes.peak_observed": peak_ws,
        "host_to_device_bytes": int(raw.get("host_to_device_bytes", 0)),
        "device_to_host_bytes": int(raw.get("device_to_host_bytes", 0)),
    }


def reset_peak_stats(c_ext: Any = None, *, device: int | None = None) -> None:
    global _peak_workspace_bytes
    with _stats_lock:
        _peak_workspace_bytes = 0
    if c_ext is not None and hasattr(c_ext, "reset_peak_memory_stats"):
        try:
            c_ext.reset_peak_memory_stats(-1 if device is None else int(device))
        except TypeError:
            c_ext.reset_peak_memory_stats()
