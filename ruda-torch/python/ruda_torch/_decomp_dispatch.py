"""On-device ``torch._decomp`` ATen/PrimTorch decomposition dispatch and fallback controls for ``ruda:0``.

Architecture:
1. **Tier 1 (Native RUDA GPU kernels)**: All C++ and Python ``PrivateUse1`` kernels registered by
   ``ruda_torch`` take strict precedence and are never overridden.
2. **Tier 2 (On-device GPU ATen & PrimTorch decompositions)**: Any remaining ``aten::*`` operator
   present in :data:`torch._decomp.decomposition_table` (plus missing ``prims::*`` reference ops and
   synthesized ``.out`` / unary in-place ``_`` variants) is decomposed into Tier-1 RUDA GPU primitives,
   executing 100% on ``ruda:0`` with full autograd and zero host transfers.
3. **Tier 3 (Configurable catch-all fallback)**: Defaults to strict ``"error"`` mode (preserving
   zero silent CPU fallback). Users can opt into ``"cpu"`` fallback globally via
   ``RUDA_TORCH_FALLBACK=cpu`` / :func:`set_fallback_mode` or locally via :func:`fallback_mode`.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import os
import threading
from typing import Any
import warnings

import torch


_MODE_TO_CODE = {
    "error": 0,
    "strict": 0,
    "off": 0,
    "none": 0,
    "cpu": 1,
    "auto": 1,
}
_CODE_TO_MODE = {
    0: "error",
    1: "cpu",
}

_TLS = threading.local()
_STATS_LOCK = threading.Lock()
_DECOMP_CALLS = 0
_DECOMP_OP_HITS: dict[str, int] = {}
_REGISTERED_ATEN_DECOMPS: list[str] = []
_REGISTERED_PRIM_DECOMPS: list[str] = []
_REGISTERED_SYNTH_OPS: list[str] = []
_ATEN_DECOMP_LIB: torch.library.Library | None = None
_PRIM_DECOMP_LIB: torch.library.Library | None = None
_INSTALLED = False


def _active_set() -> set[Any]:
    active = getattr(_TLS, "active", None)
    if active is None:
        active = set()
        _TLS.active = active
    return active


def _record_decomp_hit(op_key: str) -> None:
    global _DECOMP_CALLS
    with _STATS_LOCK:
        _DECOMP_CALLS += 1
        _DECOMP_OP_HITS[op_key] = _DECOMP_OP_HITS.get(op_key, 0) + 1


def _is_pure_view_schema(schema: Any) -> bool:
    """Return True if the schema aliases an input without mutating it (pure view op)."""
    for arg in schema.arguments:
        alias = arg.alias_info
        if alias is not None and not alias.is_write:
            for ret in schema.returns:
                if ret.alias_info is not None and not ret.alias_info.is_write:
                    return True
    return False


def _move_tree_to_cpu(obj: Any, ruda_devices: list[torch.device]) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.device.type == "ruda":
            ruda_devices.append(obj.device)
            return obj.detach().to("cpu")
        return obj
    if isinstance(obj, list):
        return [_move_tree_to_cpu(x, ruda_devices) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tree_to_cpu(x, ruda_devices) for x in obj)
    if isinstance(obj, torch.device) and obj.type == "ruda":
        ruda_devices.append(obj)
        return torch.device("cpu")
    return obj


def _move_tree_to_ruda(obj: Any, target_device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.device.type == "cpu":
            return obj.to(target_device)
        return obj
    if isinstance(obj, list):
        return [_move_tree_to_ruda(x, target_device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tree_to_ruda(x, target_device) for x in obj)
    return obj


def _python_cpu_fallback(op_overload: Any, op_key: str, args: tuple[Any, ...], kwargs: dict[str, Any], c_ext: Any) -> Any:
    """Execute ``op_overload`` on CPU when decomposition encounters a cycle or unsupported sub-op in ``cpu`` mode."""
    if hasattr(c_ext, "get_fallback_warn") and c_ext.get_fallback_warn():
        warnings.warn(
            f"RUDA GPU decomposition fallback for {op_key}: executing on CPU (RUDA_TORCH_FALLBACK=cpu).",
            RuntimeWarning,
            stacklevel=2,
        )
    ruda_devices: list[torch.device] = []
    cpu_args = _move_tree_to_cpu(args, ruda_devices)
    cpu_kwargs = {k: _move_tree_to_cpu(v, ruda_devices) for k, v in kwargs.items()}
    target_dev = ruda_devices[0] if ruda_devices else torch.device("ruda:0")

    out_kw = kwargs.get("out")
    cpu_res = op_overload(*cpu_args, **cpu_kwargs)

    # Copy back any in-place mutated first argument (e.g. foo_(self, ...))
    schema = op_overload._schema
    if schema.arguments and schema.arguments[0].alias_info is not None and schema.arguments[0].alias_info.is_write:
        if args and isinstance(args[0], torch.Tensor) and args[0].device.type == "ruda":
            cpu_self = cpu_args[0]
            if args[0].shape != cpu_self.shape:
                args[0].resize_(cpu_self.shape)
            args[0].copy_(cpu_self)
            if isinstance(cpu_res, torch.Tensor) and cpu_res is cpu_self:
                return args[0]

    if out_kw is not None:
        if isinstance(out_kw, torch.Tensor) and out_kw.device.type == "ruda" and isinstance(cpu_res, torch.Tensor):
            if out_kw.shape != cpu_res.shape:
                out_kw.resize_(cpu_res.shape)
            out_kw.copy_(cpu_res)
            return out_kw
        if isinstance(out_kw, (tuple, list)) and isinstance(cpu_res, (tuple, list)):
            for dst, src in zip(out_kw, cpu_res):
                if isinstance(dst, torch.Tensor) and dst.device.type == "ruda" and isinstance(src, torch.Tensor):
                    if dst.shape != src.shape:
                        dst.resize_(src.shape)
                    dst.copy_(src)
            return out_kw

    return _move_tree_to_ruda(cpu_res, target_dev)


def _make_decomp_wrapper(op_overload: Any, decomp_fn: Any, op_key: str, c_ext: Any):
    def _wrapped(*args: Any, **kwargs: Any):
        active = _active_set()
        if op_overload in active:
            if hasattr(c_ext, "get_fallback_mode") and int(c_ext.get_fallback_mode()) == 1:
                return _python_cpu_fallback(op_overload, op_key, args, kwargs, c_ext)
            raise NotImplementedError(
                f"RUDA GPU operator not implemented: {op_key}; CPU fallback is disabled "
                f"(set RUDA_TORCH_FALLBACK=cpu or ruda_torch.set_fallback_mode('cpu') to enable)"
            )
        active.add(op_overload)
        try:
            _record_decomp_hit(op_key)
            return decomp_fn(*args, **kwargs)
        except NotImplementedError:
            if hasattr(c_ext, "get_fallback_mode") and int(c_ext.get_fallback_mode()) == 1:
                return _python_cpu_fallback(op_overload, op_key, args, kwargs, c_ext)
            raise
        finally:
            active.discard(op_overload)

    return _wrapped


def _make_out_wrapper(functional_op: Any, op_key: str):
    def _out_impl(*args: Any, out: torch.Tensor, **kwargs: Any):
        _record_decomp_hit(op_key)
        res = functional_op(*args, **kwargs)
        if not torch.can_cast(res.dtype, out.dtype):
            raise RuntimeError(
                f"result type {res.dtype} can't be cast to the desired output type {out.dtype}"
            )
        if out.shape != res.shape:
            out.resize_(res.shape)
        out.copy_(res)
        return out

    return _out_impl


def _make_inplace_unary_wrapper(functional_op: Any, op_key: str):
    def _inplace_impl(self: torch.Tensor, *args: Any, **kwargs: Any):
        _record_decomp_hit(op_key)
        res = functional_op(self, *args, **kwargs)
        if not torch.can_cast(res.dtype, self.dtype):
            raise RuntimeError(
                f"result type {res.dtype} can't be cast to the desired output type {self.dtype}"
            )
        if self.shape != res.shape:
            raise RuntimeError(
                f"output with shape {tuple(self.shape)} doesn't match the broadcast shape {tuple(res.shape)}"
            )
        self.copy_(res)
        return self

    return _inplace_impl


_SKIP_DECOMP_SHORT_NAMES = frozenset(
    {
        "copy_",
        "_to_copy",
        "clone",
        "resize_",
        "set_",
        "as_strided",
        "empty",
        "empty_strided",
        "zero_",
        "fill_",
        "bernoulli_",
        "normal_",
        "uniform_",
        "random_",
    }
)


def _install_prim_fallbacks(c_ext: Any) -> None:
    """Ensure ``torch.ops.prims.*`` factory/reference ops used by ``torch._refs`` run on ``ruda:0``."""
    global _PRIM_DECOMP_LIB
    if not hasattr(c_ext, "has_privateuse1_kernel"):
        return
    try:
        importlib.import_module("torch._prims")
    except Exception:
        return
    if not hasattr(torch.ops, "prims"):
        return

    lib = torch.library.Library("prims", "IMPL", "PrivateUse1")
    prims_ns = torch.ops.prims
    for attr in dir(prims_ns):
        if attr.startswith("_"):
            continue
        try:
            packet = getattr(prims_ns, attr)
        except Exception:
            continue
        overloads = getattr(packet, "overloads", None)
        if not callable(overloads):
            continue
        for ov_name in overloads():
            try:
                ov = getattr(packet, ov_name)
            except Exception:
                continue
            impl_aten = getattr(ov, "impl_aten", None)
            if not callable(impl_aten):
                continue
            schema_name = f"prims::{attr}"
            dispatch_ov = "" if ov_name == "default" else ov_name
            if c_ext.has_privateuse1_kernel(schema_name, dispatch_ov):
                continue
            reg_name = attr if ov_name == "default" else f"{attr}.{ov_name}"
            try:
                lib.impl(reg_name, impl_aten)
                _REGISTERED_PRIM_DECOMPS.append(f"{schema_name}.{ov_name}")
            except Exception:
                continue
    _PRIM_DECOMP_LIB = lib


def install_aten_decompositions(c_ext: Any) -> int:
    """Register missing ``PrivateUse1`` ATen operators from :mod:`torch._decomp` onto ``ruda:0``."""
    global _ATEN_DECOMP_LIB, _INSTALLED
    if _INSTALLED:
        return len(_REGISTERED_ATEN_DECOMPS)
    _INSTALLED = True

    flag = os.environ.get("RUDA_TORCH_DECOMP", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return 0
    if not hasattr(c_ext, "has_privateuse1_kernel"):
        return 0

    _install_prim_fallbacks(c_ext)

    try:
        from torch._decomp import decomposition_table
    except Exception:
        return 0

    lib = torch.library.Library("aten", "IMPL", "PrivateUse1")

    for op_overload, decomp_fn in list(decomposition_table.items()):
        if not isinstance(op_overload, torch._ops.OpOverload) or not callable(decomp_fn):
            continue
        schema = op_overload._schema
        full_name = schema.name  # e.g. "aten::mish"
        if not full_name.startswith("aten::"):
            continue
        short_name = full_name[6:]
        if (
            short_name in _SKIP_DECOMP_SHORT_NAMES
            or short_name.startswith(
                (
                    "quantized_",
                    "_quantized_",
                    "_empty_affine_quantized",
                    "_empty_per_channel",
                    "sym_",
                    "_assert",
                )
            )
        ):
            continue
        if _is_pure_view_schema(schema):
            continue

        raw_ov = op_overload._overloadname
        c_ov = "" if raw_ov in ("", "default") else raw_ov
        if c_ext.has_privateuse1_kernel(full_name, c_ov):
            continue

        reg_name = short_name if not c_ov else f"{short_name}.{c_ov}"
        op_key = full_name if not c_ov else f"{full_name}.{c_ov}"
        wrapper = _make_decomp_wrapper(op_overload, decomp_fn, op_key, c_ext)
        try:
            lib.impl(reg_name, wrapper)
            _REGISTERED_ATEN_DECOMPS.append(op_key)
        except Exception:
            continue

    # Synthesize missing single-tensor `.out` and unary/parameterized `foo_` overloads for
    # pure functional ATen operators whose `.default` overload is already covered on PrivateUse1.
    for short_name in sorted(dir(torch.ops.aten)):
        if short_name.startswith("_") or short_name.endswith("_") or short_name in _SKIP_DECOMP_SHORT_NAMES:
            continue
        if short_name.startswith(("quantized_", "sym_")):
            continue
        try:
            packet = getattr(torch.ops.aten, short_name, None)
        except Exception:
            continue
        if packet is None or not hasattr(packet, "default"):
            continue
        if not c_ext.has_privateuse1_kernel(f"aten::{short_name}", ""):
            continue
        func_ov = packet.default
        func_schema = func_ov._schema
        if (
            len(func_schema.arguments) < 1
            or str(func_schema.arguments[0].type) != "Tensor"
            or any(arg.alias_info is not None for arg in func_schema.arguments)
            or len(func_schema.returns) != 1
            or str(func_schema.returns[0].type) != "Tensor"
            or func_schema.returns[0].alias_info is not None
        ):
            continue

        # 1. Missing `<op>.out`
        if hasattr(packet, "out") and not c_ext.has_privateuse1_kernel(f"aten::{short_name}", "out"):
            out_ov = packet.out
            out_schema = out_ov._schema
            out_args = out_schema.arguments
            if (
                len(out_schema.returns) == 1
                and str(out_schema.returns[0].type) == "Tensor"
                and len(out_args) == len(func_schema.arguments) + 1
                and out_args[-1].name == "out"
                and out_args[-1].kwarg_only
                and str(out_args[-1].type) == "Tensor"
                and all(
                    a.name == b.name and str(a.type) == str(b.type) and a.kwarg_only == b.kwarg_only
                    for a, b in zip(func_schema.arguments, out_args[:-1])
                )
            ):
                op_key = f"aten::{short_name}.out"
                try:
                    lib.impl(f"{short_name}.out", _make_out_wrapper(func_ov, op_key))
                    _REGISTERED_SYNTH_OPS.append(op_key)
                except Exception:
                    pass

        # 2. Missing unary/parameterized in-place `<op>_.default`
        inplace_name = f"{short_name}_"
        inplace_packet = getattr(torch.ops.aten, inplace_name, None)
        if (
            inplace_packet is not None
            and hasattr(inplace_packet, "default")
            and not c_ext.has_privateuse1_kernel(f"aten::{inplace_name}", "")
        ):
            inp_ov = inplace_packet.default
            inp_schema = inp_ov._schema
            if (
                len(inp_schema.arguments) == len(func_schema.arguments)
                and len(inp_schema.returns) == 1
                and str(inp_schema.returns[0].type) == "Tensor"
                and all(
                    a.name == b.name
                    and str(a.type) == str(b.type)
                    and not a.kwarg_only
                    and not b.kwarg_only
                    for a, b in zip(func_schema.arguments, inp_schema.arguments)
                )
            ):
                op_key = f"aten::{inplace_name}"
                try:
                    lib.impl(inplace_name, _make_inplace_unary_wrapper(func_ov, op_key))
                    _REGISTERED_SYNTH_OPS.append(op_key)
                except Exception:
                    pass

    # Register remaining composite GPU decompositions not listed in torch._decomp.decomposition_table.
    def _linear_backward(self: torch.Tensor, grad_output: torch.Tensor, weight: torch.Tensor, output_mask: list[bool]):
        _record_decomp_hit("aten::linear_backward")
        go_2d = grad_output.reshape(-1, grad_output.shape[-1])
        x_2d = self.reshape(-1, self.shape[-1])
        dx = go_2d.mm(weight).reshape(self.shape) if output_mask[0] else None
        dw = go_2d.t().mm(x_2d) if output_mask[1] else None
        db = go_2d.sum(0) if output_mask[2] else None
        return dx, dw, db

    extra_impls = [
        ("linear_backward", "", _linear_backward),
        ("index.Tensor_hacked_twin", "Tensor_hacked_twin", lambda self, indices: torch.ops.aten.index.Tensor(self, indices)),
        (
            "index_put.hacked_twin",
            "hacked_twin",
            lambda self, indices, values, accumulate=False: torch.ops.aten.index_put.default(
                self, indices, values, accumulate
            ),
        ),
        (
            "index_put_.hacked_twin",
            "hacked_twin",
            lambda self, indices, values, accumulate=False: torch.ops.aten.index_put_.default(
                self, indices, values, accumulate
            ),
        ),
    ]
    for reg_key, ov_suffix, fn in extra_impls:
        base_name = reg_key.split(".", 1)[0]
        if not c_ext.has_privateuse1_kernel(f"aten::{base_name}", ov_suffix):
            try:
                lib.impl(reg_key, fn)
                _REGISTERED_SYNTH_OPS.append(f"aten::{reg_key}")
            except Exception:
                pass

    _ATEN_DECOMP_LIB = lib
    return len(_REGISTERED_ATEN_DECOMPS)


def get_fallback_mode(*, c_ext: Any = None) -> str:
    """Return the current catch-all fallback policy (``'error'`` or ``'cpu'``)."""
    if c_ext is None:
        from . import _C as c_ext
    code = int(c_ext.get_fallback_mode()) if hasattr(c_ext, "get_fallback_mode") else 0
    return _CODE_TO_MODE.get(code, "error")


def set_fallback_mode(mode: str, *, warn: bool | None = None, c_ext: Any = None) -> str:
    """Configure the catch-all fallback policy for unimplemented ATen operators.

    Parameters
    ----------
    mode : ``"error"`` | ``"cpu"``
        ``"error"`` (default) raises ``NotImplementedError`` on unimplemented ops that have
        neither a native RUDA GPU kernel nor a ``torch._decomp`` GPU decomposition.
        ``"cpu"`` (or ``"auto"``) executes remaining unimplemented ops via ATen's boxed CPU fallback.
    warn : bool, optional
        Emit a one-time ``UserWarning`` per operator that falls back to CPU (default ``True``).

    Returns
    -------
    str
        The previously active fallback mode.
    """
    if c_ext is None:
        from . import _C as c_ext
    if not isinstance(mode, str):
        raise TypeError(f"fallback mode must be a string, got {type(mode)!r}")
    key = mode.strip().lower()
    if key not in _MODE_TO_CODE:
        raise ValueError(f"Unsupported fallback mode {mode!r}; expected 'error' or 'cpu'")
    if not hasattr(c_ext, "set_fallback_mode"):
        if _MODE_TO_CODE[key] != 0:
            raise RuntimeError("Rebuild ruda_torch._C to enable configurable CPU fallback")
        return "error"
    effective_warn = bool(c_ext.get_fallback_warn()) if warn is None else bool(warn)
    prev_code = int(c_ext.set_fallback_mode(_MODE_TO_CODE[key], effective_warn))
    return _CODE_TO_MODE.get(prev_code, "error")


@contextmanager
def fallback_mode(mode: str, *, warn: bool | None = None, c_ext: Any = None):
    """Scoped context manager temporarily setting :func:`set_fallback_mode`."""
    if c_ext is None:
        from . import _C as c_ext
    prev_mode = get_fallback_mode(c_ext=c_ext)
    prev_warn = bool(c_ext.get_fallback_warn()) if hasattr(c_ext, "get_fallback_warn") else True
    set_fallback_mode(mode, warn=warn, c_ext=c_ext)
    try:
        yield
    finally:
        set_fallback_mode(prev_mode, warn=prev_warn, c_ext=c_ext)


def fallback_stats(*, c_ext: Any = None) -> dict[str, Any]:
    """Return decomposition and CPU fallback execution counters."""
    if c_ext is None:
        from . import _C as c_ext
    cpu_info = c_ext.cpu_fallback_stats() if hasattr(c_ext, "cpu_fallback_stats") else {"calls": 0, "ops": {}}
    with _STATS_LOCK:
        decomp_calls = _DECOMP_CALLS
        decomp_ops = dict(_DECOMP_OP_HITS)
    return {
        "mode": get_fallback_mode(c_ext=c_ext),
        "decomposed_ops_registered": len(_REGISTERED_ATEN_DECOMPS),
        "synthesized_ops_registered": len(_REGISTERED_SYNTH_OPS),
        "prim_ops_registered": len(_REGISTERED_PRIM_DECOMPS),
        "decomposed_calls": decomp_calls,
        "decomposed_ops": decomp_ops,
        "cpu_fallback_calls": int(cpu_info["calls"]),
        "cpu_fallback_ops": dict(cpu_info["ops"]),
    }


def reset_fallback_stats(*, c_ext: Any = None) -> None:
    """Reset both GPU decomposition and CPU fallback statistics."""
    global _DECOMP_CALLS
    if c_ext is None:
        from . import _C as c_ext
    if hasattr(c_ext, "reset_cpu_fallback_stats"):
        c_ext.reset_cpu_fallback_stats()
    with _STATS_LOCK:
        _DECOMP_CALLS = 0
        _DECOMP_OP_HITS.clear()


def decomposed_aten_ops() -> tuple[str, ...]:
    """Return the tuple of ``aten::*`` operator overloads registered via ``torch._decomp``."""
    return tuple(_REGISTERED_ATEN_DECOMPS)
