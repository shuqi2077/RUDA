"""Expand ATen ``addmm``, ``baddbmm``, and ``linear`` into native-graph-capturable ``mm``/``bmm`` + broadcast arithmetic.

Preserves internal ``t``/``transpose`` views so ``StaticGraph``'s ``_fuse_transposed_matmul``
lowers ``F.linear(x, w, b)`` directly into ``mm_rhs_transposed`` + ``add_broadcast`` without
breaking native region capture. Keeps ``alpha == 0`` on eager ATen so IEEE-754 ``0 * NaN``
semantics on ``beta * bias`` are never altered.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Graph, GraphModule, Node

_ADDMM = torch.ops.aten.addmm.default
_BADDBMM = torch.ops.aten.baddbmm.default
_LINEAR = torch.ops.aten.linear.default
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def _value(node: Any) -> torch.Tensor | None:
    if not isinstance(node, Node):
        return None
    val = node.meta.get("val", node.meta.get("example_value"))
    return val if isinstance(val, torch.Tensor) else None


def _is_valid_tensor(t: torch.Tensor | None, *, allow_cpu: bool) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    if not allow_cpu and not isinstance(t, FakeTensor):
        return False
    if t.dtype not in _FLOATS or t.layout != torch.strided or t.is_conj() or t.is_neg():
        return False
    if not 0 <= t.ndim <= 8 or any(type(d) is not int or d <= 0 for d in t.shape) or t.numel() > 2**32 - 1:
        return False
    if allow_cpu and t.device.type == "cpu":
        return True
    from .device_api import is_valid_ruda_tensor_device

    pkg = sys.modules.get(__package__ or "")
    c_ext = getattr(pkg, "_C", None) if pkg is not None else None
    return is_valid_ruda_tensor_device(t.device, c_ext)


def _make_meta(ref: torch.Tensor, shape: tuple[int, ...], *, strides: tuple[int, ...] | None = None) -> torch.Tensor:
    fake_mode = getattr(ref, "fake_mode", None)
    if fake_mode is not None:
        with fake_mode:
            if strides is not None:
                return torch.empty_strided(shape, strides, dtype=ref.dtype, device=ref.device)
            return torch.empty(shape, dtype=ref.dtype, device=ref.device)
    if strides is not None:
        return torch.empty_strided(shape, strides, dtype=ref.dtype, device=ref.device)
    return torch.empty(shape, dtype=ref.dtype, device=ref.device)


def _contract(node: Node, *, allow_cpu: bool) -> tuple[str, dict[str, Any], torch.Tensor] | None:
    if node.op != "call_function" or node.target not in (_ADDMM, _BADDBMM, _LINEAR):
        return None
    out = _value(node)
    if not _is_valid_tensor(out, allow_cpu=allow_cpu) or not out.is_contiguous():
        return None

    if node.target in (_ADDMM, _BADDBMM):
        is_bmm = node.target == _BADDBMM
        expected_rank = 3 if is_bmm else 2
        names = ("input", "batch1", "batch2") if is_bmm else ("input", "mat1", "mat2")
        if len(node.args) != 3 or set(node.kwargs) - {"beta", "alpha"}:
            return None
        bias_node, lhs_node, rhs_node = node.args
        if not all(isinstance(x, Node) for x in (bias_node, lhs_node, rhs_node)):
            return None
        beta = node.kwargs.get("beta", 1)
        alpha = node.kwargs.get("alpha", 1)
        if type(beta) not in (int, float) or type(alpha) not in (int, float):
            return None
        beta_f, alpha_f = float(beta), float(alpha)
        if not (math.isfinite(beta_f) and math.isfinite(alpha_f)) or alpha_f == 0.0:
            return None
        bias, lhs, rhs = _value(bias_node), _value(lhs_node), _value(rhs_node)
        if not all(_is_valid_tensor(t, allow_cpu=allow_cpu) for t in (bias, lhs, rhs)):
            return None
        assert bias is not None and lhs is not None and rhs is not None
        if (
            lhs.device != out.device
            or rhs.device != out.device
            or bias.device != out.device
            or lhs.dtype != out.dtype
            or rhs.dtype != out.dtype
            or bias.dtype != out.dtype
            or lhs.ndim != expected_rank
            or rhs.ndim != expected_rank
            or out.ndim != expected_rank
            or lhs.shape[-1] != rhs.shape[-2]
            or (is_bmm and lhs.shape[0] != rhs.shape[0])
        ):
            return None
        try:
            bshape = torch.broadcast_shapes(tuple(out.shape), tuple(bias.shape))
        except RuntimeError:
            return None
        if tuple(bshape) != tuple(out.shape):
            return None
        return (
            "baddbmm" if is_bmm else "addmm",
            {
                "bias": bias_node,
                "lhs": lhs_node,
                "rhs": rhs_node,
                "beta": beta_f,
                "alpha": alpha_f,
            },
            out,
        )

    # aten.linear.default(input, weight, bias=None)
    if not 2 <= len(node.args) <= 3 or set(node.kwargs) - {"bias"}:
        return None
    inp_node = node.args[0]
    w_node = node.args[1]
    bias_node = node.args[2] if len(node.args) == 3 else node.kwargs.get("bias")
    if not isinstance(inp_node, Node) or not isinstance(w_node, Node):
        return None
    if bias_node is not None and not isinstance(bias_node, Node):
        return None
    inp, w = _value(inp_node), _value(w_node)
    if not _is_valid_tensor(inp, allow_cpu=allow_cpu) or not _is_valid_tensor(w, allow_cpu=allow_cpu):
        return None
    assert inp is not None and w is not None
    if (
        inp.ndim < 2
        or w.ndim != 2
        or inp.device != out.device
        or w.device != out.device
        or inp.dtype != out.dtype
        or w.dtype != out.dtype
        or inp.shape[-1] != w.shape[1]
        or tuple(out.shape) != (*inp.shape[:-1], w.shape[0])
    ):
        return None
    if bias_node is not None:
        b = _value(bias_node)
        if (
            not _is_valid_tensor(b, allow_cpu=allow_cpu)
            or b.device != out.device
            or b.dtype != out.dtype
            or tuple(b.shape) not in ((w.shape[0],), (1, w.shape[0]))
        ):
            return None
    return (
        "linear",
        {"input": inp_node, "weight": w_node, "bias": bias_node},
        out,
    )


def expand_linear_ops(gm: GraphModule, *, allow_cpu: bool = False) -> GraphModule:
    """Rewrite eligible ``addmm`` / ``baddbmm`` / ``linear`` nodes into native-region primitives."""
    contracts = {
        node: contract
        for node in gm.graph.nodes
        if (contract := _contract(node, allow_cpu=allow_cpu)) is not None
    }
    if not contracts:
        return gm

    graph = Graph()
    env: dict[Node, Node] = {}

    def emit(target: Any, args: tuple[Any, ...], ref: torch.Tensor, shape: tuple[int, ...], *, kwargs: dict[str, Any] | None = None, strides: tuple[int, ...] | None = None) -> Node:
        n = graph.call_function(target, args, kwargs or {})
        n.meta["val"] = _make_meta(ref, shape, strides=strides)
        return n

    def ensure_contiguous_input(src_node: Node, ref: torch.Tensor) -> Node:
        val = _value(src_node)
        assert val is not None
        if val.is_contiguous() or src_node.target in (
            torch.ops.aten.t.default,
            torch.ops.aten.transpose.int,
            torch.ops.aten.permute.default,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten._unsafe_view.default,
        ):
            return env[src_node]
        return emit(
            torch.ops.aten.clone.default,
            (env[src_node],),
            ref,
            tuple(val.shape),
            kwargs={"memory_format": torch.contiguous_format},
        )

    for node in gm.graph.nodes:
        if node not in contracts:
            copied = graph.node_copy(node, lambda old: env[old])
            copied.meta = dict(node.meta)
            env[node] = copied
            continue

        kind, params, out_meta = contracts[node]
        out_shape = tuple(out_meta.shape)
        if kind in ("addmm", "baddbmm"):
            lhs = ensure_contiguous_input(params["lhs"], out_meta)
            rhs = ensure_contiguous_input(params["rhs"], out_meta)
            mm_target = torch.ops.aten.bmm.default if kind == "baddbmm" else torch.ops.aten.mm.default
            prod = emit(mm_target, (lhs, rhs), out_meta, out_shape)
            alpha_f: float = params["alpha"]
            beta_f: float = params["beta"]
            if alpha_f != 1.0:
                prod = emit(torch.ops.aten.mul.Scalar, (prod, alpha_f), out_meta, out_shape)
            if beta_f != 0.0:
                bias = ensure_contiguous_input(params["bias"], out_meta)
                prod = emit(
                    torch.ops.aten.add.Tensor,
                    (prod, bias),
                    out_meta,
                    out_shape,
                    kwargs={} if beta_f == 1.0 else {"alpha": beta_f},
                )
            env[node] = prod
        else:
            inp_orig = params["input"]
            inp_val = _value(inp_orig)
            w_val = _value(params["weight"])
            assert inp_val is not None and w_val is not None
            inp = ensure_contiguous_input(inp_orig, out_meta)
            w = ensure_contiguous_input(params["weight"], out_meta)
            rows = int(inp_val.numel()) // int(inp_val.shape[-1])
            k_dim = int(inp_val.shape[-1])
            n_dim = int(w_val.shape[0])
            flat_in = (
                inp
                if inp_val.ndim == 2
                else emit(torch.ops.aten.reshape.default, (inp, (rows, k_dim)), out_meta, (rows, k_dim))
            )
            wt = emit(
                torch.ops.aten.t.default,
                (w,),
                out_meta,
                (k_dim, n_dim),
                strides=(1, k_dim),
            )
            mm_out = emit(torch.ops.aten.mm.default, (flat_in, wt), out_meta, (rows, n_dim))
            if params["bias"] is not None:
                bias = ensure_contiguous_input(params["bias"], out_meta)
                mm_out = emit(torch.ops.aten.add.Tensor, (mm_out, bias), out_meta, (rows, n_dim))
            env[node] = (
                mm_out
                if len(out_shape) == 2
                else emit(torch.ops.aten.reshape.default, (mm_out, out_shape), out_meta, out_shape)
            )

    result = GraphModule(gm, graph)
    result.graph.lint()
    result.recompile()
    return result
