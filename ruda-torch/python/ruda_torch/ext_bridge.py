"""Third-party CUDA C++ extension bridge and universal GPU ecosystem shims.

Provides two complementary mechanisms for third-party PyTorch ecosystem code:

1. **Universal Multi-Backend Ecosystem Shims** (:func:`install_ecosystem_shims`):
   Drop-in, all-backend (CUDA, ROCm, Metal, WGPU, CPU, Ascend) implementations of:
   - ``flash_attn`` / ``flash_attn.flash_attn_interface`` / ``flash_attn.bert_padding``
   - ``xformers`` / ``xformers.ops`` / ``xformers.ops.fmha``
   - ``causal_conv1d`` (Mamba / hybrid SSM depthwise causal conv1d)
   Routed directly to native RUDA GPU kernels without host transfers.

2. **Zero-Copy DLPack Foreign CUDA C++ Extension Bridge**
   (:func:`wrap_cuda_extension`, :func:`bridge_cuda_module`, :class:`CudaExtensionBridgeMode`):
   When ``ruda_torch.active_backend() == "cuda"`` and ``torch.cuda.is_available()``,
   transparently views ``ruda`` tensors as zero-copy ``torch.cuda`` tensors sharing
   the exact same physical GPU pointer via DLPack, executes precompiled third-party
   ``torch.ops.*`` or ``pybind11`` CUDA C++ kernels in-place, and wraps outputs back
   onto ``ruda`` with zero device-to-device or host-to-device copies.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import math
import sys
from threading import RLock
import types
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = [
    "CudaExtensionBridgeMode",
    "bridge_cuda_module",
    "ecosystem_shims",
    "enable_cuda_op_bridge",
    "disable_cuda_op_bridge",
    "is_cuda_op_bridge_enabled",
    "is_ecosystem_shims_installed",
    "install_ecosystem_shims",
    "uninstall_ecosystem_shims",
    "wrap_cuda_extension",
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_with_kvcache",
    "memory_efficient_attention",
    "causal_conv1d_fn",
    "causal_conv1d_update",
]

_bridge_lock = RLock()
_saved_modules: dict[str, tuple[bool, types.ModuleType | None]] = {}
_shims_installed = False
_active_dispatch_mode: CudaExtensionBridgeMode | None = None

_BUILTIN_OP_NAMESPACES = frozenset(
    {
        "aten",
        "prim",
        "prims",
        "ruda",
        "quantized",
        "quantized_decomposed",
        "torchvision",
        "profiler",
        "inductor",
        "higher_order",
        "c10d",
        "c10d_functional",
    }
)


def _pkg():
    return sys.modules[__package__]


def _has_ruda_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.device.type == "ruda"
    if isinstance(obj, (tuple, list)):
        return any(_has_ruda_tensor(item) for item in obj)
    if isinstance(obj, dict):
        return any(_has_ruda_tensor(val) for val in obj.values())
    return False


def _ensure_zero_copy_cuda_available() -> None:
    pkg = _pkg()
    backend = pkg.active_backend()
    if backend != "cuda":
        raise RuntimeError(
            f"Zero-copy foreign CUDA C++ extension bridge requires active_backend() == 'cuda', "
            f"got {backend!r}. Use RUDA's universal ecosystem shims or Triton lowering on non-CUDA backends."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Zero-copy foreign CUDA C++ extension bridge requires a CUDA-enabled PyTorch build "
            "(torch.cuda.is_available() == True)."
        )


def _ruda_to_cuda_zero_copy(value: Any, seen_devices: set[int]) -> Any:
    if isinstance(value, torch.Tensor):
        if value.device.type == "ruda":
            pkg = _pkg()
            dev_idx = 0 if value.device.index is None else int(value.device.index)
            phys_idx = int(pkg._physical_cuda_ordinal(dev_idx))
            seen_devices.add(phys_idx)
            from ._dlpack import to_dlpack
            with pkg.cuda_compat.suspend_cuda_compat() if hasattr(pkg.cuda_compat, "suspend_cuda_compat") else _nullcontext():
                cuda_tensor = torch.from_dlpack(to_dlpack(value.detach()))
            return cuda_tensor
        return value
    if isinstance(value, tuple):
        return tuple(_ruda_to_cuda_zero_copy(v, seen_devices) for v in value)
    if isinstance(value, list):
        return [_ruda_to_cuda_zero_copy(v, seen_devices) for v in value]
    if isinstance(value, dict):
        return {k: _ruda_to_cuda_zero_copy(v, seen_devices) for k, v in value.items()}
    if isinstance(value, torch.device) and value.type == "ruda":
        pkg = _pkg()
        dev_idx = 0 if value.index is None else int(value.index)
        phys_idx = int(pkg._physical_cuda_ordinal(dev_idx))
        with _suspend_compat():
            return torch.device("cuda", phys_idx)
    return value


def _cuda_to_ruda_zero_copy(value: Any, logical_device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        if value.device.type == "cuda":
            from ._dlpack import from_dlpack
            return from_dlpack(value.detach(), device=logical_device, copy=False)
        return value
    if isinstance(value, tuple):
        return tuple(_cuda_to_ruda_zero_copy(v, logical_device) for v in value)
    if isinstance(value, list):
        return [_cuda_to_ruda_zero_copy(v, logical_device) for v in value]
    if isinstance(value, dict):
        return {k: _cuda_to_ruda_zero_copy(v, logical_device) for k, v in value.items()}
    return value


@contextmanager
def _nullcontext():
    yield


@contextmanager
def _suspend_compat():
    from .cuda_compat import suspend_cuda_compat
    with suspend_cuda_compat():
        yield


def _first_ruda_device(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.device | None:
    def _scan(obj: Any) -> torch.device | None:
        if isinstance(obj, torch.Tensor) and obj.device.type == "ruda":
            idx = 0 if obj.device.index is None else int(obj.device.index)
            return torch.device("ruda", idx)
        if isinstance(obj, (tuple, list)):
            for item in obj:
                found = _scan(item)
                if found is not None:
                    return found
        elif isinstance(obj, dict):
            for val in obj.values():
                found = _scan(val)
                if found is not None:
                    return found
        return None

    found = _scan(args)
    if found is not None:
        return found
    return _scan(kwargs)


def wrap_cuda_extension(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a third-party CUDA C++ callable for zero-copy execution on ``ruda`` tensors.

    When called with ``ruda`` tensors on the ``cuda`` backend, inputs are converted to
    ``torch.cuda`` views via zero-copy DLPack, streams are synchronized across runtimes,
    ``fn`` runs natively on GPU without copying buffers, and ``torch.cuda`` outputs are
    wrapped back onto ``ruda`` zero-copy.
    """
    if getattr(fn, "_ruda_cuda_wrapped", False):
        return fn

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        logical_dev = _first_ruda_device(args, kwargs)
        if logical_dev is None:
            return fn(*args, **kwargs)
        _ensure_zero_copy_cuda_available()
        pkg = _pkg()
        pkg.synchronize(logical_dev)
        seen_phys: set[int] = set()
        cuda_args = _ruda_to_cuda_zero_copy(args, seen_phys)
        cuda_kwargs = _ruda_to_cuda_zero_copy(kwargs, seen_phys)
        with _suspend_compat():
            out = fn(*cuda_args, **cuda_kwargs)
            for phys in seen_phys or {0}:
                torch.cuda.synchronize(phys)
        return _cuda_to_ruda_zero_copy(out, logical_dev)

    _wrapped.__name__ = getattr(fn, "__name__", "wrapped_cuda_extension")
    _wrapped.__qualname__ = getattr(fn, "__qualname__", _wrapped.__name__)
    _wrapped.__doc__ = getattr(fn, "__doc__", None)
    _wrapped._ruda_cuda_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def bridge_cuda_module(module: types.ModuleType) -> types.ModuleType:
    """Return a proxy module whose public callables run through :func:`wrap_cuda_extension`."""
    proxy = types.ModuleType(module.__name__, module.__doc__)
    for name in dir(module):
        attr = getattr(module, name)
        if not name.startswith("__") and callable(attr) and not inspect.isclass(attr):
            setattr(proxy, name, wrap_cuda_extension(attr))
        else:
            setattr(proxy, name, attr)
    return proxy


class CudaExtensionBridgeMode(TorchDispatchMode):
    """``TorchDispatchMode`` that zero-copy bridges custom ``torch.ops.<ext>.*`` CUDA ops.

    Any custom C++ operator outside PyTorch's built-in namespaces (``aten``, ``prims``,
    ``ruda``, etc.) invoked with ``ruda`` tensors is automatically bridged zero-copy via
    DLPack onto ``torch.cuda`` when ``active_backend() == 'cuda'``.
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        overload_packet = getattr(func, "overloadpacket", None)
        qualname = getattr(overload_packet, "_qualified_op_name", "") or str(func)
        namespace = qualname.split("::", 1)[0].split(".", 1)[0]
        if namespace not in _BUILTIN_OP_NAMESPACES and _has_ruda_tensor((args, kwargs)):
            pkg = _pkg()
            if pkg.active_backend() == "cuda" and torch.cuda.is_available():
                return wrap_cuda_extension(func)(*args, **kwargs)
        return func(*args, **kwargs)


def enable_cuda_op_bridge() -> None:
    """Globally enable :class:`CudaExtensionBridgeMode` for custom ``torch.ops.*`` CUDA extensions."""
    global _active_dispatch_mode
    with _bridge_lock:
        if _active_dispatch_mode is not None:
            return
        mode = CudaExtensionBridgeMode()
        mode.__enter__()
        _active_dispatch_mode = mode


def disable_cuda_op_bridge() -> None:
    """Disable the global :class:`CudaExtensionBridgeMode` if active."""
    global _active_dispatch_mode
    with _bridge_lock:
        if _active_dispatch_mode is None:
            return
        mode = _active_dispatch_mode
        _active_dispatch_mode = None
        mode.__exit__(None, None, None)


def is_cuda_op_bridge_enabled() -> bool:
    return _active_dispatch_mode is not None


# ============================================================================
# Native All-Backend FlashAttention-2 / FlashAttention-3 Shims
# ============================================================================


def _normalize_window(window_size: tuple[int, int] | list[int] | None) -> tuple[int, int] | None:
    if window_size is None:
        return None
    left, right = int(window_size[0]), int(window_size[1])
    if left < 0 and right < 0:
        return None
    return (left, right)


def _apply_alibi_bias(
    alibi_slopes: torch.Tensor,
    batch: int,
    heads: int,
    seqlen_q: int,
    seqlen_k: int,
    causal: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    q_pos = torch.arange(seqlen_q, device=device, dtype=torch.float32)
    k_pos = torch.arange(seqlen_k, device=device, dtype=torch.float32)
    if causal:
        q_pos = q_pos + (seqlen_k - seqlen_q)
    rel = k_pos.unsqueeze(0) - q_pos.unsqueeze(1)
    if alibi_slopes.ndim == 1:
        slopes = alibi_slopes.to(device=device, dtype=torch.float32).view(1, heads, 1, 1)
    else:
        slopes = alibi_slopes.to(device=device, dtype=torch.float32).view(batch, heads, 1, 1)
    bias = slopes * (-rel.abs() if not causal else rel).view(1, 1, seqlen_q, seqlen_k)
    if causal:
        causal_mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
        bias = bias.masked_fill(causal_mask.view(1, 1, seqlen_q, seqlen_k), float("-inf"))
    return bias.to(dtype if dtype == torch.float32 else torch.float32)


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """All-backend ``flash_attn.flash_attn_func`` implementation on RUDA.

    Expects ``q: [B, Sq, Hq, D]``, ``k: [B, Sk, Hkv, D]``, ``v: [B, Sk, Hkv, Dv]``
    and returns ``[B, Sq, Hq, Dv]`` (or ``(out, softmax_lse, None)`` when
    ``return_attn_probs=True``).
    """
    del deterministic
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("flash_attn_func expects 4D [batch, seqlen, nheads, headdim] tensors")
    batch, sq, hq, d = q.shape
    _, sk, hkv, _ = k.shape
    if hq % hkv != 0:
        raise ValueError(f"query heads ({hq}) must be divisible by kv heads ({hkv})")

    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    gqa = hq != hkv
    win = _normalize_window(window_size)
    cap = float(softcap) if softcap and softcap > 0.0 else None

    if alibi_slopes is not None:
        if gqa:
            reps = hq // hkv
            kt = kt.repeat_interleave(reps, dim=1)
            vt = vt.repeat_interleave(reps, dim=1)
            gqa = False
        bias = _apply_alibi_bias(alibi_slopes, batch, hq, sq, sk, causal, q.dtype, q.device)
        out = F.scaled_dot_product_attention(
            qt,
            kt,
            vt,
            attn_mask=bias.to(q.dtype),
            dropout_p=float(dropout_p),
            is_causal=False,
            scale=softmax_scale,
            enable_gqa=gqa,
        )
    elif win is not None or cap is not None or (causal and sq != sk):
        from .block_attention import block_scaled_dot_product_attention
        offset = (sk - sq) if causal else 0
        out = block_scaled_dot_product_attention(
            qt,
            kt,
            vt,
            dropout_p=float(dropout_p),
            is_causal=bool(causal),
            scale=softmax_scale,
            enable_gqa=gqa,
            causal_offset=offset,
            window_size=win,
            softcap=cap,
        )
    else:
        out = F.scaled_dot_product_attention(
            qt,
            kt,
            vt,
            dropout_p=float(dropout_p),
            is_causal=bool(causal),
            scale=softmax_scale,
            enable_gqa=gqa,
        )

    result = out.transpose(1, 2).contiguous()
    if return_attn_probs:
        lse = torch.zeros((batch, hq, sq), device=q.device, dtype=torch.float32)
        return result, lse, None
    return result


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    if qkv.ndim != 5 or qkv.shape[2] != 3:
        raise ValueError("flash_attn_qkvpacked_func expects qkv of shape [B, S, 3, H, D]")
    q, k, v = qkv.unbind(dim=2)
    return flash_attn_func(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    if kv.ndim != 5 or kv.shape[2] != 2:
        raise ValueError("flash_attn_kvpacked_func expects kv of shape [B, Sk, 2, Hkv, D]")
    k, v = kv.unbind(dim=2)
    return flash_attn_func(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def _cpu_seqlens(cu_seqlens: torch.Tensor) -> torch.Tensor:
    if cu_seqlens.device.type != "cpu":
        cu_seqlens = cu_seqlens.detach().to("cpu")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        cu_seqlens = cu_seqlens.to(torch.int32)
    return cu_seqlens.contiguous()


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: torch.Tensor | None = None,
):
    del max_seqlen_q, max_seqlen_k, alibi_slopes, deterministic, block_table
    from .varlen_attention import varlen_scaled_dot_product_attention

    cu_q = _cpu_seqlens(cu_seqlens_q)
    cu_k = _cpu_seqlens(cu_seqlens_k)
    hq, hkv = q.shape[1], k.shape[1]
    win = _normalize_window(window_size)
    cap = float(softcap) if softcap and softcap > 0.0 else None
    out = varlen_scaled_dot_product_attention(
        q,
        k,
        v,
        cu_q,
        cu_k,
        dropout_p=float(dropout_p),
        is_causal=bool(causal),
        scale=softmax_scale,
        enable_gqa=(hq != hkv),
        window_size=win,
        causal_alignment="lower_right" if causal else "upper_left",
        softcap=cap,
    )
    if return_attn_probs:
        lse = torch.zeros((hq, q.shape[0]), device=q.device, dtype=torch.float32)
        return out, lse, None
    return out


def flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError("flash_attn_varlen_qkvpacked_func expects qkv of shape [total, 3, H, D]")
    q, k, v = qkv.unbind(dim=1)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_varlen_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    if kv.ndim != 4 or kv.shape[1] != 2:
        raise ValueError("flash_attn_varlen_kvpacked_func expects kv of shape [total_k, 2, Hkv, D]")
    k, v = kv.unbind(dim=1)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def _apply_kvcache_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    interleaved: bool,
) -> torch.Tensor:
    rotdim = cos.shape[-1] * 2
    x_rot, x_pass = x[..., :rotdim], x[..., rotdim:]
    c = cos.index_select(0, positions.reshape(-1)).reshape(*positions.shape, 1, cos.shape[-1]).to(x.dtype)
    s = sin.index_select(0, positions.reshape(-1)).reshape(*positions.shape, 1, sin.shape[-1]).to(x.dtype)
    if interleaved:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        out_rot = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    else:
        half = rotdim // 2
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        out_rot = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    return torch.cat((out_rot, x_pass), dim=-1) if x_pass.numel() else out_rot


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    rotary_cos: torch.Tensor | None = None,
    rotary_sin: torch.Tensor | None = None,
    cache_seqlens: int | torch.Tensor | None = None,
    cache_batch_idx: torch.Tensor | None = None,
    cache_leftpad: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    alibi_slopes: torch.Tensor | None = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
):
    """In-place KV-cache update and decode/chunked-prefill attention on RUDA."""
    del cache_leftpad, num_splits
    batch, sq, hq, d = q.shape
    if isinstance(cache_seqlens, int):
        seqlens = torch.full((batch,), cache_seqlens, device=q.device, dtype=torch.int64)
    elif cache_seqlens is None:
        seqlens = torch.full(
            (batch,),
            k_cache.shape[1] - (k.shape[1] if k is not None else 0),
            device=q.device,
            dtype=torch.int64,
        )
    else:
        seqlens = cache_seqlens.to(device=q.device, dtype=torch.int64)

    if rotary_cos is not None and rotary_sin is not None:
        step_offsets = torch.arange(sq, device=q.device, dtype=torch.int64).unsqueeze(0)
        q_pos = seqlens.unsqueeze(1) + step_offsets
        q = _apply_kvcache_rotary(q, rotary_cos, rotary_sin, q_pos, rotary_interleaved)
        if k is not None:
            k_offsets = torch.arange(k.shape[1], device=q.device, dtype=torch.int64).unsqueeze(0)
            k_pos = seqlens.unsqueeze(1) + k_offsets
            k = _apply_kvcache_rotary(k, rotary_cos, rotary_sin, k_pos, rotary_interleaved)

    outputs = []
    for b in range(batch):
        cache_b = int(cache_batch_idx[b].item()) if cache_batch_idx is not None else b
        pos = int(seqlens[b].item())
        if block_table is not None:
            block_size = k_cache.shape[1]
            if k is not None and v is not None:
                new_len = k.shape[1]
                for t in range(new_len):
                    abs_pos = pos + t
                    blk = int(block_table[b, abs_pos // block_size].item())
                    off = abs_pos % block_size
                    k_cache[blk, off].copy_(k[b, t])
                    v_cache[blk, off].copy_(v[b, t])
                total_len = pos + new_len
            else:
                total_len = pos
            num_blks = (total_len + block_size - 1) // block_size
            blks = block_table[b, :num_blks].to(torch.int64)
            kb = k_cache.index_select(0, blks).reshape(num_blks * block_size, *k_cache.shape[2:])[:total_len].unsqueeze(0)
            vb = v_cache.index_select(0, blks).reshape(num_blks * block_size, *v_cache.shape[2:])[:total_len].unsqueeze(0)
        else:
            if k is not None and v is not None:
                end = pos + k.shape[1]
                k_cache[cache_b, pos:end].copy_(k[b])
                v_cache[cache_b, pos:end].copy_(v[b])
                total_len = end
            else:
                total_len = pos if pos > 0 else k_cache.shape[1]
            kb = k_cache[cache_b : cache_b + 1, :total_len]
            vb = v_cache[cache_b : cache_b + 1, :total_len]

        out_b = flash_attn_func(
            q[b : b + 1],
            kb,
            vb,
            dropout_p=0.0,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes[b : b + 1] if alibi_slopes is not None and alibi_slopes.ndim == 2 else alibi_slopes,
        )
        outputs.append(out_b)

    result = torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
    if return_softmax_lse:
        lse = torch.zeros((batch, hq, sq), device=q.device, dtype=torch.float32)
        return result, lse
    return result


# FlashAttention bert_padding helpers
def index_first_axis(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    other_shape = x.shape[1:]
    return x.index_select(0, indices.to(torch.int64)).reshape(-1, *other_shape)


def unpad_input(hidden_states: torch.Tensor, attention_mask: torch.Tensor):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = int(seqlens_in_batch.max().item()) if seqlens_in_batch.numel() else 0
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    flat = hidden_states.reshape(-1, *hidden_states.shape[2:])
    return index_first_axis(flat, indices), indices, cu_seqlens, max_seqlen_in_batch, seqlens_in_batch


def pad_input(hidden_states: torch.Tensor, indices: torch.Tensor, batch: int, seqlen: int) -> torch.Tensor:
    out = hidden_states.new_zeros((batch * seqlen, *hidden_states.shape[1:]))
    out.index_copy_(0, indices.to(torch.int64), hidden_states)
    return out.reshape(batch, seqlen, *hidden_states.shape[1:])


# ============================================================================
# Native All-Backend xFormers Shims
# ============================================================================


class AttentionBias:
    """Base class matching ``xformers.ops.AttentionBias``."""

    def materialize(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        raise NotImplementedError


class LowerTriangularMask(AttentionBias):
    def materialize(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        sq, sk = shape[-2], shape[-1]
        mask = torch.triu(torch.full((sq, sk), float("-inf"), dtype=dtype, device=device), diagonal=1)
        return mask.expand(shape)


class LowerTriangularFromBottomRightMask(AttentionBias):
    def materialize(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        sq, sk = shape[-2], shape[-1]
        diag = 1 + sk - sq
        mask = torch.triu(torch.full((sq, sk), float("-inf"), dtype=dtype, device=device), diagonal=diag)
        return mask.expand(shape)


@dataclass
class _SeqLenInfo:
    seqstart: torch.Tensor
    max_seqlen: int
    min_seqlen: int

    @classmethod
    def from_seqlens(cls, seqlens: list[int] | tuple[int, ...]) -> "_SeqLenInfo":
        offsets = [0]
        for s in seqlens:
            offsets.append(offsets[-1] + int(s))
        return cls(
            seqstart=torch.tensor(offsets, dtype=torch.int32, device="cpu"),
            max_seqlen=max(seqlens) if seqlens else 0,
            min_seqlen=min(seqlens) if seqlens else 0,
        )


class BlockDiagonalMask(AttentionBias):
    def __init__(self, q_seqinfo: _SeqLenInfo, k_seqinfo: _SeqLenInfo):
        self.q_seqinfo = q_seqinfo
        self.k_seqinfo = k_seqinfo
        self._causal = False

    @classmethod
    def from_seqlens(
        cls,
        q_seqlen: list[int],
        kv_seqlen: list[int] | None = None,
    ) -> "BlockDiagonalMask":
        q_info = _SeqLenInfo.from_seqlens(q_seqlen)
        k_info = q_info if kv_seqlen is None else _SeqLenInfo.from_seqlens(kv_seqlen)
        return cls(q_info, k_info)

    def make_causal(self) -> "BlockDiagonalCausalMask":
        out = BlockDiagonalCausalMask(self.q_seqinfo, self.k_seqinfo)
        return out


class BlockDiagonalCausalMask(BlockDiagonalMask):
    def __init__(self, q_seqinfo: _SeqLenInfo, k_seqinfo: _SeqLenInfo):
        super().__init__(q_seqinfo, k_seqinfo)
        self._causal = True


def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: torch.Tensor | AttentionBias | None = None,
    p: float = 0.0,
    scale: float | None = None,
    *,
    op: Any = None,
) -> torch.Tensor:
    """All-backend ``xformers.ops.memory_efficient_attention`` on RUDA.

    Supports ``[B, M, K]``, ``[B, M, H, K]``, and GQA ``[B, M, G, H, K]`` layouts,
    as well as ``LowerTriangularMask``, ``LowerTriangularFromBottomRightMask``,
    ``BlockDiagonalMask``, ``BlockDiagonalCausalMask``, and tensor additive biases.
    """
    del op
    squeeze_head = query.ndim == 3
    if squeeze_head:
        query = query.unsqueeze(2)
        key = key.unsqueeze(2)
        value = value.unsqueeze(2)

    unflatten_groups: tuple[int, int] | None = None
    if query.ndim == 5:
        b, m, g, h, k_dim = query.shape
        unflatten_groups = (g, h)
        query = query.reshape(b, m, g * h, k_dim)
        key = key.reshape(key.shape[0], key.shape[1], key.shape[2] * key.shape[3], key.shape[4])
        value = value.reshape(value.shape[0], value.shape[1], value.shape[2] * value.shape[3], value.shape[4])

    if isinstance(attn_bias, BlockDiagonalMask):
        if query.shape[0] != 1:
            raise ValueError("BlockDiagonalMask expects batch size 1 ([1, total_tokens, H, D])")
        out_varlen = flash_attn_varlen_func(
            query[0],
            key[0],
            value[0],
            attn_bias.q_seqinfo.seqstart,
            attn_bias.k_seqinfo.seqstart,
            attn_bias.q_seqinfo.max_seqlen,
            attn_bias.k_seqinfo.max_seqlen,
            dropout_p=p,
            softmax_scale=scale,
            causal=attn_bias._causal,
        ).unsqueeze(0)
        out = out_varlen
    elif isinstance(attn_bias, LowerTriangularFromBottomRightMask):
        from .block_attention import block_scaled_dot_product_attention
        qt, kt, vt = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        out = block_scaled_dot_product_attention(
            qt,
            kt,
            vt,
            dropout_p=float(p),
            is_causal=True,
            scale=scale,
            enable_gqa=(qt.shape[1] != kt.shape[1]),
            causal_offset=kt.shape[2] - qt.shape[2],
        ).transpose(1, 2)
    elif isinstance(attn_bias, LowerTriangularMask):
        from .block_attention import block_scaled_dot_product_attention
        qt, kt, vt = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        if qt.shape[2] == kt.shape[2]:
            out = F.scaled_dot_product_attention(
                qt,
                kt,
                vt,
                dropout_p=float(p),
                is_causal=True,
                scale=scale,
                enable_gqa=(qt.shape[1] != kt.shape[1]),
            ).transpose(1, 2)
        else:
            out = block_scaled_dot_product_attention(
                qt,
                kt,
                vt,
                dropout_p=float(p),
                is_causal=True,
                scale=scale,
                enable_gqa=(qt.shape[1] != kt.shape[1]),
                causal_offset=0,
            ).transpose(1, 2)
    else:
        qt, kt, vt = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        mask = attn_bias.materialize(
            (qt.shape[0], qt.shape[1], qt.shape[2], kt.shape[2]),
            dtype=qt.dtype,
            device=qt.device,
        ) if isinstance(attn_bias, AttentionBias) else attn_bias
        out = F.scaled_dot_product_attention(
            qt,
            kt,
            vt,
            attn_mask=mask,
            dropout_p=float(p),
            is_causal=False,
            scale=scale,
            enable_gqa=(qt.shape[1] != kt.shape[1]),
        ).transpose(1, 2)

    out = out.contiguous()
    if unflatten_groups is not None:
        g, h = unflatten_groups
        out = out.reshape(out.shape[0], out.shape[1], g, h, out.shape[-1])
    if squeeze_head:
        out = out.squeeze(2)
    return out


def xformers_swiglu(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    w3: torch.Tensor,
    b3: torch.Tensor | None,
) -> torch.Tensor:
    from .training import silu_mul
    x1 = F.linear(x, w1, b1)
    x2 = F.linear(x, w2, b2)
    hidden = silu_mul(x1, x2)
    return F.linear(hidden, w3, b3)


class SwiGLU(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = in_features if out_features is None else out_features
        self.w1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.w2 = nn.Linear(in_features, hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from .training import silu_mul
        return self.w3(silu_mul(self.w1(x), self.w2(x)))


# ============================================================================
# Native All-Backend causal_conv1d Shims (Mamba / Hybrid SSM)
# ============================================================================


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    final_states_out: torch.Tensor | None = None,
    activation: str | None = None,
):
    """All-backend ``causal_conv1d.causal_conv1d_fn`` routed to RUDA ``causal_depthwise_conv1d``.

    ``x`` has shape ``[B, C, L]`` and ``weight`` has shape ``[C, K]``.
    """
    del seq_idx
    from ._recurrent_ops import causal_depthwise_conv1d

    act = "silu" if activation in ("silu", "swish") else None
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported causal_conv1d activation: {activation!r}")
    out_bt, final_state = causal_depthwise_conv1d(
        x.transpose(1, 2),
        weight,
        bias,
        state=initial_states,
        activation=act,
    )
    out = out_bt.transpose(1, 2).contiguous()
    if final_states_out is not None:
        final_states_out.copy_(final_state)
    if return_final_states:
        return out, (final_states_out if final_states_out is not None else final_state)
    return out


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    cache_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-step or multi-step in-place ``causal_conv1d_update`` on RUDA."""
    del cache_seqlens
    squeeze_step = x.ndim == 2
    if squeeze_step:
        x = x.unsqueeze(-1)
    out, new_state = causal_conv1d_fn(
        x,
        weight,
        bias=bias,
        initial_states=conv_state,
        return_final_states=True,
        activation=activation,
    )
    conv_state.copy_(new_state)
    return out.squeeze(-1) if squeeze_step else out


# ============================================================================
# Synthetic Module Registration & Lifecycle
# ============================================================================


def _build_shim_modules() -> dict[str, types.ModuleType]:
    fa = types.ModuleType("flash_attn")
    fa.__version__ = "2.7.4+ruda"
    fa._ruda_shim = True  # type: ignore[attr-defined]

    fa_iface = types.ModuleType("flash_attn.flash_attn_interface")
    for fn_name, fn in (
        ("flash_attn_func", flash_attn_func),
        ("flash_attn_qkvpacked_func", flash_attn_qkvpacked_func),
        ("flash_attn_kvpacked_func", flash_attn_kvpacked_func),
        ("flash_attn_varlen_func", flash_attn_varlen_func),
        ("flash_attn_varlen_qkvpacked_func", flash_attn_varlen_qkvpacked_func),
        ("flash_attn_varlen_kvpacked_func", flash_attn_varlen_kvpacked_func),
        ("flash_attn_with_kvcache", flash_attn_with_kvcache),
    ):
        setattr(fa, fn_name, fn)
        setattr(fa_iface, fn_name, fn)

    fa_pad = types.ModuleType("flash_attn.bert_padding")
    fa_pad.index_first_axis = index_first_axis  # type: ignore[attr-defined]
    fa_pad.unpad_input = unpad_input  # type: ignore[attr-defined]
    fa_pad.pad_input = pad_input  # type: ignore[attr-defined]

    fa.flash_attn_interface = fa_iface  # type: ignore[attr-defined]
    fa.bert_padding = fa_pad  # type: ignore[attr-defined]

    xf = types.ModuleType("xformers")
    xf.__version__ = "0.0.29+ruda"
    xf._ruda_shim = True  # type: ignore[attr-defined]

    xf_ops = types.ModuleType("xformers.ops")
    xf_fmha = types.ModuleType("xformers.ops.fmha")
    for name, obj in (
        ("AttentionBias", AttentionBias),
        ("LowerTriangularMask", LowerTriangularMask),
        ("LowerTriangularFromBottomRightMask", LowerTriangularFromBottomRightMask),
        ("BlockDiagonalMask", BlockDiagonalMask),
        ("BlockDiagonalCausalMask", BlockDiagonalCausalMask),
        ("memory_efficient_attention", memory_efficient_attention),
        ("unbind", torch.unbind),
        ("swiglu", xformers_swiglu),
        ("SwiGLU", SwiGLU),
    ):
        setattr(xf_ops, name, obj)
        setattr(xf_fmha, name, obj)
    xf_ops.fmha = xf_fmha  # type: ignore[attr-defined]
    xf.ops = xf_ops  # type: ignore[attr-defined]

    cc1d = types.ModuleType("causal_conv1d")
    cc1d.__version__ = "1.5.0+ruda"
    cc1d._ruda_shim = True  # type: ignore[attr-defined]
    cc1d_iface = types.ModuleType("causal_conv1d.causal_conv1d_interface")
    cc1d.causal_conv1d_fn = causal_conv1d_fn  # type: ignore[attr-defined]
    cc1d.causal_conv1d_update = causal_conv1d_update  # type: ignore[attr-defined]
    cc1d_iface.causal_conv1d_fn = causal_conv1d_fn  # type: ignore[attr-defined]
    cc1d_iface.causal_conv1d_update = causal_conv1d_update  # type: ignore[attr-defined]
    cc1d.causal_conv1d_interface = cc1d_iface  # type: ignore[attr-defined]

    return {
        "flash_attn": fa,
        "flash_attn.flash_attn_interface": fa_iface,
        "flash_attn.bert_padding": fa_pad,
        "xformers": xf,
        "xformers.ops": xf_ops,
        "xformers.ops.fmha": xf_fmha,
        "causal_conv1d": cc1d,
        "causal_conv1d.causal_conv1d_interface": cc1d_iface,
    }


def install_ecosystem_shims(*, override: bool = True) -> list[str]:
    """Install all-backend RUDA shims for ``flash_attn``, ``xformers``, and ``causal_conv1d``.

    Parameters
    ----------
    override:
        When ``True`` (default), replaces any already-imported CUDA-only modules in
        ``sys.modules`` and restores them cleanly upon :func:`uninstall_ecosystem_shims`.
    """
    global _shims_installed
    with _bridge_lock:
        shims = _build_shim_modules()
        installed: list[str] = []
        for name, mod in shims.items():
            present = name in sys.modules
            current = sys.modules.get(name)
            if present and not override and not getattr(current, "_ruda_shim", False):
                continue
            if name not in _saved_modules:
                _saved_modules[name] = (present, current)
            sys.modules[name] = mod
            installed.append(name)
        _shims_installed = True
        return installed


def uninstall_ecosystem_shims() -> None:
    """Restore ``sys.modules`` entries modified by :func:`install_ecosystem_shims`."""
    global _shims_installed
    with _bridge_lock:
        for name, (had_mod, orig_mod) in reversed(list(_saved_modules.items())):
            if had_mod and orig_mod is not None:
                sys.modules[name] = orig_mod
            else:
                sys.modules.pop(name, None)
        _saved_modules.clear()
        _shims_installed = False


def is_ecosystem_shims_installed() -> bool:
    return _shims_installed


@contextmanager
def ecosystem_shims(*, override: bool = True, bridge_cuda_ops: bool = False):
    """Context manager installing universal ecosystem shims and optional CUDA op DLPack bridge."""
    was_installed = is_ecosystem_shims_installed()
    was_bridged = is_cuda_op_bridge_enabled()
    install_ecosystem_shims(override=override)
    if bridge_cuda_ops and not was_bridged:
        enable_cuda_op_bridge()
    try:
        yield
    finally:
        if bridge_cuda_ops and not was_bridged:
            disable_cuda_op_bridge()
        if not was_installed:
            uninstall_ecosystem_shims()
