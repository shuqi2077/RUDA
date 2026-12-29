"""Named ``"ruda"`` TorchDynamo backend and pre-AOT FX graph optimization passes.

Enables standard PyTorch usage::

    import torch
    import ruda_torch

    compiled = torch.compile(model, backend="ruda")
    compiled = torch.compile(model, backend="ruda", options={"native": "auto"})
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import operator
from typing import Any

import torch
from torch.fx import GraphModule, Node

from .compiler import CompileOptions, RudaBackend

_FLOATS = (torch.float32, torch.float16, torch.bfloat16)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_TANH_COEFF = 0.044715


def _node_tensor(node: Any) -> torch.Tensor | None:
    if not isinstance(node, Node):
        return None
    val = node.meta.get("val", node.meta.get("example_value"))
    return val if isinstance(val, torch.Tensor) else None


def _is_graph_output_arg(node: Node) -> bool:
    return any(user.op == "output" for user in node.users)


def _is_clean_floating_tensor(t: torch.Tensor | None) -> bool:
    return (
        t is not None
        and t.dtype in _FLOATS
        and t.layout == torch.strided
        and not t.is_conj()
        and not t.is_neg()
        and t.ndim >= 1
        and all(type(d) is int and d >= 0 for d in t.shape)
    )


def eliminate_redundant_layout_and_casts(gm: GraphModule) -> GraphModule:
    """Remove provably no-op internal ``.contiguous()`` and identity ``.to(dtype)`` calls."""
    aten = torch.ops.aten
    changed = False
    for node in list(gm.graph.nodes):
        if _is_graph_output_arg(node):
            continue
        # 1. Redundant .contiguous() on an already-contiguous strided tensor
        if node.op == "call_method" and node.target == "contiguous" and len(node.args) >= 1:
            mem_fmt = node.kwargs.get(
                "memory_format",
                node.args[1] if len(node.args) > 1 else torch.contiguous_format,
            )
            if len(node.args) <= 2 and set(node.kwargs) <= {"memory_format"} and mem_fmt in (
                torch.contiguous_format,
                torch.preserve_format,
            ):
                src = node.args[0]
                src_val = _node_tensor(src)
                if (
                    src_val is not None
                    and src_val.layout == torch.strided
                    and src_val.is_contiguous()
                ):
                    node.replace_all_uses_with(src)
                    gm.graph.erase_node(node)
                    changed = True
                    continue
        if (
            node.op == "call_function"
            and node.target == aten.contiguous.default
            and 1 <= len(node.args) <= 2
            and not node.kwargs
        ):
            mem_fmt = node.args[1] if len(node.args) == 2 else torch.contiguous_format
            if mem_fmt in (torch.contiguous_format, torch.preserve_format):
                src = node.args[0]
                src_val = _node_tensor(src)
                if (
                    src_val is not None
                    and src_val.layout == torch.strided
                    and src_val.is_contiguous()
                ):
                    node.replace_all_uses_with(src)
                    gm.graph.erase_node(node)
                    changed = True
                    continue

        # 2. Identity x.to(dtype) when copy=False and dtype/device already match
        if node.op == "call_method" and node.target == "to" and 1 <= len(node.args) <= 2:
            if node.kwargs.get("copy", False) or node.kwargs.get("memory_format") is not None:
                continue
            if not (set(node.kwargs) <= {"dtype", "device", "non_blocking", "copy", "memory_format"}):
                continue
            src = node.args[0]
            src_val = _node_tensor(src)
            out_val = _node_tensor(node)
            if src_val is None or out_val is None:
                continue
            arg1 = node.args[1] if len(node.args) == 2 else None
            target_dtype = node.kwargs.get("dtype", arg1 if isinstance(arg1, torch.dtype) else None)
            target_device = node.kwargs.get(
                "device",
                torch.device(arg1) if isinstance(arg1, (str, torch.device)) else None,
            )
            if arg1 is not None and not isinstance(arg1, (torch.dtype, str, torch.device)):
                continue
            dtype_matches = target_dtype is None or target_dtype == src_val.dtype
            device_matches = target_device is None or torch.device(target_device) == src_val.device
            if (
                dtype_matches
                and device_matches
                and out_val.dtype == src_val.dtype
                and out_val.device == src_val.device
            ):
                node.replace_all_uses_with(src)
                gm.graph.erase_node(node)
                changed = True

    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm


def _match_view_source(node: Node) -> Node | None:
    if node.kwargs:
        return None
    if node.op == "call_method" and node.target in ("view", "reshape") and len(node.args) >= 2:
        return node.args[0] if isinstance(node.args[0], Node) else None
    if (
        node.op == "call_function"
        and node.target
        in (
            torch.reshape,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten._unsafe_view.default,
        )
        and len(node.args) == 2
    ):
        return node.args[0] if isinstance(node.args[0], Node) else None
    return None


def _match_transpose_axes(node: Node) -> tuple[Node, int, int] | None:
    if node.kwargs:
        return None
    src: Node | None = None
    d0 = 0
    d1 = 1
    if node.op == "call_method" and node.target == "t" and len(node.args) == 1:
        src = node.args[0] if isinstance(node.args[0], Node) else None
    elif (
        node.op == "call_function"
        and node.target in (torch.t, torch.ops.aten.t.default)
        and len(node.args) == 1
    ):
        src = node.args[0] if isinstance(node.args[0], Node) else None
    elif (
        (node.op == "call_method" and node.target == "transpose" and len(node.args) == 3)
        or (
            node.op == "call_function"
            and node.target in (torch.transpose, torch.ops.aten.transpose.int)
            and len(node.args) == 3
        )
    ):
        if isinstance(node.args[0], Node) and type(node.args[1]) is int and type(node.args[2]) is int:
            src = node.args[0]
            d0, d1 = node.args[1], node.args[2]
    if src is None:
        return None
    src_val = _node_tensor(src)
    if src_val is None or src_val.ndim < 2:
        return None
    if not (-src_val.ndim <= d0 < src_val.ndim and -src_val.ndim <= d1 < src_val.ndim):
        return None
    a, b = d0 % src_val.ndim, d1 % src_val.ndim
    return (src, min(a, b), max(a, b))


def fold_consecutive_views_and_transposes(gm: GraphModule) -> GraphModule:
    """Collapse back-to-back ``view``/``reshape`` chains and involutive ``transpose`` pairs."""
    changed = False
    for node in list(gm.graph.nodes):
        if _is_graph_output_arg(node):
            continue
        out_val = _node_tensor(node)
        if out_val is None:
            continue

        # 1. Involutive transpose(transpose(x, d0, d1), d0, d1) -> x
        tr = _match_transpose_axes(node)
        if tr is not None:
            mid, a0, b0 = tr
            prev_tr = _match_transpose_axes(mid)
            if prev_tr is not None:
                orig, a1, b1 = prev_tr
                orig_val = _node_tensor(orig)
                if (
                    (a0, b0) == (a1, b1)
                    and orig_val is not None
                    and tuple(orig_val.shape) == tuple(out_val.shape)
                    and tuple(orig_val.stride()) == tuple(out_val.stride())
                ):
                    node.replace_all_uses_with(orig)
                    gm.graph.erase_node(node)
                    if not mid.users:
                        gm.graph.erase_node(mid)
                    changed = True
                    continue

        # 2. Consecutive view/reshape on contiguous strided tensor -> single reshape
        mid = _match_view_source(node)
        if mid is not None and len(mid.users) == 1:
            orig = _match_view_source(mid)
            if orig is not None:
                orig_val = _node_tensor(orig)
                if (
                    orig_val is not None
                    and orig_val.layout == torch.strided
                    and orig_val.is_contiguous()
                    and out_val.layout == torch.strided
                    and out_val.is_contiguous()
                    and all(type(d) is int and d >= 0 for d in out_val.shape)
                ):
                    with gm.graph.inserting_before(node):
                        folded = gm.graph.call_method("reshape", (orig, tuple(out_val.shape)))
                        folded.meta = dict(node.meta)
                    node.replace_all_uses_with(folded)
                    gm.graph.erase_node(node)
                    gm.graph.erase_node(mid)
                    changed = True

    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm


def _match_mul_operands(node: Node) -> tuple[Any, Any] | None:
    if (
        node.op == "call_function"
        and node.target
        in (operator.mul, torch.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
    ) or (node.op == "call_method" and node.target == "mul"):
        if len(node.args) == 2 and not node.kwargs:
            return node.args[0], node.args[1]
    return None


def _match_div_const(node: Any) -> tuple[Node, float] | None:
    if not isinstance(node, Node):
        return None
    if (
        node.op == "call_function"
        and node.target
        in (operator.truediv, torch.div, torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
    ) or (node.op == "call_method" and node.target == "div"):
        if len(node.args) == 2 and not node.kwargs:
            lhs, rhs = node.args
            if isinstance(lhs, Node) and type(rhs) in (int, float) and float(rhs) != 0.0:
                return lhs, float(rhs)
    return None


def _match_add_operands(node: Any) -> tuple[Any, Any] | None:
    if not isinstance(node, Node):
        return None
    if (
        node.op == "call_function"
        and node.target
        in (operator.add, torch.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
    ) or (node.op == "call_method" and node.target == "add"):
        if len(node.args) == 2 and node.kwargs.get("alpha", 1) == 1 and set(node.kwargs) <= {"alpha"}:
            return node.args[0], node.args[1]
    return None


def _match_add_eps(node: Any) -> tuple[Node, float] | None:
    added = _match_add_operands(node)
    if added is None:
        return None
    lhs, rhs = added
    if isinstance(lhs, Node) and type(rhs) in (int, float):
        return lhs, float(rhs)
    if isinstance(rhs, Node) and type(lhs) in (int, float):
        return rhs, float(lhs)
    return None


def _match_unary(node: Any, fn_targets: tuple[Any, ...], method_name: str) -> Node | None:
    if not isinstance(node, Node) or node.kwargs or len(node.args) != 1:
        return None
    if (node.op == "call_function" and node.target in fn_targets) or (
        node.op == "call_method" and node.target == method_name
    ):
        return node.args[0] if isinstance(node.args[0], Node) else None
    return None


def _match_rsqrt(node: Any) -> Node | None:
    return _match_unary(node, (torch.rsqrt, torch.ops.aten.rsqrt.default), "rsqrt")


def _match_sigmoid(node: Any) -> Node | None:
    return _match_unary(
        node,
        (torch.sigmoid, torch.nn.functional.sigmoid, torch.ops.aten.sigmoid.default),
        "sigmoid",
    )


def _match_erf(node: Any) -> Node | None:
    return _match_unary(node, (torch.erf, torch.ops.aten.erf.default), "erf")


def _match_tanh(node: Any) -> Node | None:
    return _match_unary(
        node,
        (torch.tanh, torch.nn.functional.tanh, torch.ops.aten.tanh.default),
        "tanh",
    )


def _match_last_dim_mean(node: Any, expected_ndim: int) -> Node | None:
    if not isinstance(node, Node):
        return None
    is_mean_fn = node.op == "call_function" and node.target in (torch.mean, torch.ops.aten.mean.dim)
    is_mean_method = node.op == "call_method" and node.target == "mean"
    if not (is_mean_fn or is_mean_method) or len(node.args) < 1:
        return None
    bound = dict(zip(("self", "dim", "keepdim", "dtype"), node.args))
    bound.update(node.kwargs)
    bound.setdefault("keepdim", False)
    bound.setdefault("dtype", None)
    if set(bound) != {"self", "dim", "keepdim", "dtype"}:
        return None
    dim = bound["dim"]
    valid_dims = (-1, expected_ndim - 1, [-1], (-1,), [expected_ndim - 1], (expected_ndim - 1,))
    if dim not in valid_dims or bound["keepdim"] is not True:
        return None
    if bound["dtype"] not in (None, torch.float32):
        return None
    return bound["self"] if isinstance(bound["self"], Node) else None


def _match_square(node: Any, expected_src: Node) -> bool:
    if not isinstance(node, Node):
        return False
    if (
        (
            node.op == "call_function"
            and node.target in (operator.pow, torch.pow, torch.ops.aten.pow.Tensor_Scalar)
        )
        or (node.op == "call_method" and node.target == "pow")
    ) and node.args in ((expected_src, 2), (expected_src, 2.0)) and not node.kwargs:
        return True
    if (
        (node.op == "call_function" and node.target in (torch.square, torch.ops.aten.square.default))
        or (node.op == "call_method" and node.target == "square")
    ) and node.args == (expected_src,) and not node.kwargs:
        return True
    operands = _match_mul_operands(node)
    return operands == (expected_src, expected_src)


def _match_cube(node: Any, expected_src: Node) -> bool:
    if not isinstance(node, Node):
        return False
    if (
        (
            node.op == "call_function"
            and node.target in (operator.pow, torch.pow, torch.ops.aten.pow.Tensor_Scalar)
        )
        or (node.op == "call_method" and node.target == "pow")
    ) and node.args in ((expected_src, 3), (expected_src, 3.0)) and not node.kwargs:
        return True
    operands = _match_mul_operands(node)
    if operands is None:
        return False
    lhs, rhs = operands
    return (lhs is expected_src and _match_square(rhs, expected_src)) or (
        rhs is expected_src and _match_square(lhs, expected_src)
    )


def _match_scaled_node(node: Any, expected_src: Node, target_scale: float, tol: float = 1e-4) -> bool:
    if not isinstance(node, Node):
        return False
    mul_ops = _match_mul_operands(node)
    if mul_ops is not None:
        lhs, rhs = mul_ops
        if lhs is expected_src and type(rhs) in (int, float) and abs(float(rhs) - target_scale) <= tol:
            return True
        if rhs is expected_src and type(lhs) in (int, float) and abs(float(lhs) - target_scale) <= tol:
            return True
    div_ops = _match_div_const(node)
    if div_ops is not None:
        src, denom = div_ops
        if src is expected_src and abs((1.0 / denom) - target_scale) <= tol:
            return True
    return False


def _match_dtype_cast(node: Any, target_dtype: torch.dtype) -> Node | None:
    if not isinstance(node, Node):
        return None
    out_val = _node_tensor(node)
    if out_val is None or out_val.dtype != target_dtype:
        return None
    if node.op == "call_method" and node.target == "float" and target_dtype == torch.float32:
        if len(node.args) == 1 and not node.kwargs and isinstance(node.args[0], Node):
            return node.args[0]
    if node.op == "call_method" and node.target == "to" and 1 <= len(node.args) <= 2:
        arg1 = node.args[1] if len(node.args) == 2 else node.kwargs.get("dtype")
        if arg1 == target_dtype and set(node.kwargs) <= {"dtype"} and isinstance(node.args[0], Node):
            return node.args[0]
    if (
        node.op == "call_function"
        and node.target in (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default)
        and len(node.args) >= 1
        and isinstance(node.args[0], Node)
    ):
        dtype_arg = node.args[1] if len(node.args) >= 2 else node.kwargs.get("dtype")
        if dtype_arg == target_dtype:
            return node.args[0]
    return None


def fuse_algebraic_silu(gm: GraphModule) -> GraphModule:
    """Fuse ``x * torch.sigmoid(x)`` into ``F.silu(x)`` (unlocking downstream SwiGLU ``silu_mul``)."""
    changed = False
    for node in list(gm.graph.nodes):
        mul_ops = _match_mul_operands(node)
        if mul_ops is None:
            continue
        out_val = _node_tensor(node)
        if not _is_clean_floating_tensor(out_val):
            continue
        for cand_x, cand_sig in (mul_ops, (mul_ops[1], mul_ops[0])):
            if not isinstance(cand_x, Node) or not isinstance(cand_sig, Node):
                continue
            if len(cand_sig.users) != 1:
                continue
            sig_src = _match_sigmoid(cand_sig)
            if sig_src is not cand_x:
                continue
            x_val = _node_tensor(cand_x)
            if (
                not _is_clean_floating_tensor(x_val)
                or x_val.dtype != out_val.dtype
                or x_val.device != out_val.device
                or tuple(x_val.shape) != tuple(out_val.shape)
            ):
                continue
            with gm.graph.inserting_before(node):
                fused = gm.graph.call_function(torch.nn.functional.silu, (cand_x,))
                fused.meta = dict(node.meta)
            node.replace_all_uses_with(fused)
            gm.graph.erase_node(node)
            if not cand_sig.users:
                gm.graph.erase_node(cand_sig)
            changed = True
            break

    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm


def _extract_half_x_and_one_plus_gate(node: Node) -> tuple[Node, Node, list[Node]] | None:
    """Decompose ``0.5 * x * (1 + g)`` (in any association/commutation or ``(x / 2) * (1 + g)``)."""
    mul_ops = _match_mul_operands(node)
    if mul_ops is None:
        return None
    a, b = mul_ops

    # Case 1: `0.5 * (x * (1 + g))`
    for const_side, prod_side in ((a, b), (b, a)):
        if type(const_side) in (int, float) and abs(float(const_side) - 0.5) <= 1e-6 and isinstance(prod_side, Node) and len(prod_side.users) == 1:
            inner = _match_mul_operands(prod_side)
            if inner is not None:
                for x_cand, add_cand in (inner, (inner[1], inner[0])):
                    if isinstance(x_cand, Node) and isinstance(add_cand, Node) and len(add_cand.users) == 1:
                        added = _match_add_eps(add_cand)
                        if added is not None and abs(added[1] - 1.0) <= 1e-6:
                            return x_cand, added[0], [prod_side, add_cand]

    # Case 2: `(0.5 * x) * (1 + g)` or `(x / 2) * (1 + g)` or `x * (0.5 * (1 + g))`
    for left_side, right_side in ((a, b), (b, a)):
        if not isinstance(left_side, Node) or not isinstance(right_side, Node):
            continue
        # Subcase 2a: left_side is `0.5 * x` (or `x / 2`) and right_side is `1 + g`
        if len(left_side.users) == 1 and len(right_side.users) == 1:
            added = _match_add_eps(right_side)
            if added is not None and abs(added[1] - 1.0) <= 1e-6:
                half_x_cand = None
                lm = _match_mul_operands(left_side)
                if lm is not None:
                    if isinstance(lm[0], Node) and type(lm[1]) in (int, float) and abs(float(lm[1]) - 0.5) <= 1e-6:
                        half_x_cand = lm[0]
                    elif isinstance(lm[1], Node) and type(lm[0]) in (int, float) and abs(float(lm[0]) - 0.5) <= 1e-6:
                        half_x_cand = lm[1]
                else:
                    ld = _match_div_const(left_side)
                    if ld is not None and abs(ld[1] - 2.0) <= 1e-6:
                        half_x_cand = ld[0]
                if half_x_cand is not None:
                    return half_x_cand, added[0], [left_side, right_side]

        # Subcase 2b: left_side is `x` and right_side is `0.5 * (1 + g)` (or `(1 + g) / 2`)
        if len(right_side.users) == 1:
            add_node_cand = None
            rm = _match_mul_operands(right_side)
            if rm is not None:
                if isinstance(rm[0], Node) and type(rm[1]) in (int, float) and abs(float(rm[1]) - 0.5) <= 1e-6:
                    add_node_cand = rm[0]
                elif isinstance(rm[1], Node) and type(rm[0]) in (int, float) and abs(float(rm[0]) - 0.5) <= 1e-6:
                    add_node_cand = rm[1]
            else:
                rd = _match_div_const(right_side)
                if rd is not None and abs(rd[1] - 2.0) <= 1e-6:
                    add_node_cand = rd[0]
            if add_node_cand is not None and len(add_node_cand.users) == 1:
                added = _match_add_eps(add_node_cand)
                if added is not None and abs(added[1] - 1.0) <= 1e-6:
                    return left_side, added[0], [right_side, add_node_cand]

    return None


def _erase_dead_chain(gm: GraphModule, roots: list[Node]) -> None:
    queue = list(roots)
    visited: set[Node] = set()
    while queue:
        cur = queue.pop(0)
        if cur in visited or cur.op in ("placeholder", "get_attr", "output"):
            continue
        visited.add(cur)
        if not cur.users:
            inputs = [arg for arg in cur.all_input_nodes]
            gm.graph.erase_node(cur)
            queue.extend(inputs)


def fuse_algebraic_gelu(gm: GraphModule) -> GraphModule:
    """Fuse exact ``erf`` GELU and ``tanh``-approximate GELU subgraphs into ``F.gelu``."""
    changed = False
    for node in list(gm.graph.nodes):
        out_val = _node_tensor(node)
        if not _is_clean_floating_tensor(out_val):
            continue
        extracted = _extract_half_x_and_one_plus_gate(node)
        if extracted is None:
            continue
        x_node, gate_node, dead_outer = extracted
        x_val = _node_tensor(x_node)
        if (
            not _is_clean_floating_tensor(x_val)
            or x_val.dtype != out_val.dtype
            or x_val.device != out_val.device
            or tuple(x_val.shape) != tuple(out_val.shape)
            or len(gate_node.users) != 1
        ):
            continue

        # Pattern A: exact erf GELU `0.5 * x * (1 + erf(x / sqrt(2)))`
        erf_arg = _match_erf(gate_node)
        if erf_arg is not None and len(erf_arg.users) == 1 and _match_scaled_node(erf_arg, x_node, _INV_SQRT2, tol=1e-5):
            with gm.graph.inserting_before(node):
                fused = gm.graph.call_function(
                    torch.nn.functional.gelu,
                    (x_node,),
                    {"approximate": "none"},
                )
                fused.meta = dict(node.meta)
            node.replace_all_uses_with(fused)
            gm.graph.erase_node(node)
            _erase_dead_chain(gm, [*dead_outer, gate_node, erf_arg])
            changed = True
            continue

        # Pattern B: tanh GELU `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))`
        tanh_arg = _match_tanh(gate_node)
        if tanh_arg is not None and len(tanh_arg.users) == 1:
            tm = _match_mul_operands(tanh_arg)
            if tm is None:
                continue
            poly_node = None
            if isinstance(tm[0], Node) and type(tm[1]) in (int, float) and abs(float(tm[1]) - _SQRT_2_OVER_PI) <= 1e-4:
                poly_node = tm[0]
            elif isinstance(tm[1], Node) and type(tm[0]) in (int, float) and abs(float(tm[0]) - _SQRT_2_OVER_PI) <= 1e-4:
                poly_node = tm[1]
            if poly_node is None or len(poly_node.users) != 1:
                continue
            poly_add = _match_add_operands(poly_node)
            if poly_add is None:
                continue
            matched_cubic = False
            for base_side, cubic_scaled_side in (poly_add, (poly_add[1], poly_add[0])):
                if base_side is not x_node or not isinstance(cubic_scaled_side, Node) or len(cubic_scaled_side.users) != 1:
                    continue
                cm = _match_mul_operands(cubic_scaled_side)
                if cm is None:
                    continue
                for c_const, cube_cand in (cm, (cm[1], cm[0])):
                    if (
                        type(c_const) in (int, float)
                        and abs(float(c_const) - _GELU_TANH_COEFF) <= 1e-5
                        and isinstance(cube_cand, Node)
                        and _match_cube(cube_cand, x_node)
                    ):
                        matched_cubic = True
                        break
                if matched_cubic:
                    break
            if matched_cubic:
                with gm.graph.inserting_before(node):
                    fused = gm.graph.call_function(
                        torch.nn.functional.gelu,
                        (x_node,),
                        {"approximate": "tanh"},
                    )
                    fused.meta = dict(node.meta)
                node.replace_all_uses_with(fused)
                gm.graph.erase_node(node)
                _erase_dead_chain(gm, [*dead_outer, gate_node, tanh_arg, poly_node])
                changed = True

    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm


def fuse_algebraic_rms_norm(gm: GraphModule) -> GraphModule:
    """Fuse HuggingFace/Llama/Qwen Python RMSNorm subgraphs into ``F.rms_norm``."""
    rms_norm_fn = getattr(torch.nn.functional, "rms_norm", None)
    if rms_norm_fn is None:
        return gm

    f32_info = torch.finfo(torch.float32)
    changed = False

    for node in list(gm.graph.nodes):
        mul_ops = _match_mul_operands(node)
        if mul_ops is None:
            continue
        out_val = _node_tensor(node)
        if (
            out_val is None
            or out_val.dtype not in _FLOATS
            or out_val.ndim < 1
            or any(type(d) is not int or d <= 0 for d in out_val.shape)
        ):
            continue
        hidden = out_val.shape[-1]

        # Try weighted: `normed_or_cast * weight` (either operand order), OR unweighted `work_x * rsqrt(...)`
        candidates: list[tuple[Node, Node | None, Node | None]] = []
        for left, right in (mul_ops, (mul_ops[1], mul_ops[0])):
            w_val = _node_tensor(right)
            if (
                isinstance(left, Node)
                and isinstance(right, Node)
                and w_val is not None
                and w_val.dtype == out_val.dtype
                and w_val.device == out_val.device
                and tuple(w_val.shape) == (hidden,)
            ):
                unwrapped = _match_dtype_cast(left, out_val.dtype)
                if unwrapped is not None and len(left.users) == 1:
                    candidates.append((unwrapped, right, left))
                candidates.append((left, right, None))
        candidates.append((node, None, None))

        matched = False
        for scale_node, weight_node, cast_down_node in candidates:
            if scale_node is not node and len(scale_node.users) != 1:
                continue
            scale_ops = _match_mul_operands(scale_node)
            if scale_ops is None:
                continue
            for work_x, inv_std in (scale_ops, (scale_ops[1], scale_ops[0])):
                if not isinstance(work_x, Node) or not isinstance(inv_std, Node):
                    continue
                if len(inv_std.users) != 1:
                    continue
                add_node = _match_rsqrt(inv_std)
                if add_node is None or len(add_node.users) != 1:
                    continue
                added = _match_add_eps(add_node)
                if added is None:
                    continue
                mean_node, eps = added
                if (
                    not math.isfinite(eps)
                    or not (f32_info.tiny <= eps <= f32_info.max)
                    or len(mean_node.users) != 1
                ):
                    continue
                work_val = _node_tensor(work_x)
                if work_val is None or work_val.ndim != out_val.ndim or tuple(work_val.shape) != tuple(out_val.shape):
                    continue
                sq_node = _match_last_dim_mean(mean_node, work_val.ndim)
                if sq_node is None or len(sq_node.users) != 1 or not _match_square(sq_node, work_x):
                    continue

                orig_x = work_x
                cast_up_node = None
                if work_val.dtype == torch.float32 and out_val.dtype != torch.float32:
                    if cast_down_node is None:
                        continue
                    maybe_orig = _match_dtype_cast(work_x, torch.float32)
                    if maybe_orig is None:
                        continue
                    orig_val = _node_tensor(maybe_orig)
                    if (
                        orig_val is None
                        or orig_val.dtype != out_val.dtype
                        or orig_val.device != out_val.device
                        or tuple(orig_val.shape) != tuple(out_val.shape)
                    ):
                        continue
                    if set(work_x.users) != {scale_node, sq_node}:
                        continue
                    orig_x = maybe_orig
                    cast_up_node = work_x
                elif work_val.dtype != out_val.dtype or cast_down_node is not None:
                    continue

                orig_val = _node_tensor(orig_x)
                if orig_val is None or not orig_val.is_contiguous():
                    continue

                with gm.graph.inserting_before(node):
                    fused = gm.graph.call_function(
                        rms_norm_fn,
                        (orig_x, (hidden,), weight_node, eps),
                    )
                    fused.meta = dict(node.meta)
                node.replace_all_uses_with(fused)
                gm.graph.erase_node(node)
                for dead in (
                    cast_down_node,
                    scale_node if scale_node is not node else None,
                    inv_std,
                    add_node,
                    mean_node,
                    sq_node,
                    cast_up_node,
                ):
                    if dead is not None and not dead.users:
                        gm.graph.erase_node(dead)
                changed = True
                matched = True
                break
            if matched:
                break

    if changed:
        gm.graph.lint()
        gm.recompile()
    return gm


def optimize_fx_graph(gm: GraphModule) -> GraphModule:
    """Apply safe pre-AOT FX simplifications and algebraic norm/activation fusions."""
    gm = eliminate_redundant_layout_and_casts(gm)
    gm = fold_consecutive_views_and_transposes(gm)
    gm = fuse_algebraic_rms_norm(gm)
    gm = fuse_algebraic_silu(gm)
    gm = fuse_algebraic_gelu(gm)
    gm = eliminate_redundant_layout_and_casts(gm)
    return gm


def _infer_graph_device_type(gm: GraphModule, example_inputs: Any) -> str:
    for val in example_inputs:
        if isinstance(val, torch.Tensor):
            return val.device.type
    for param in gm.parameters():
        return param.device.type
    for buf in gm.buffers():
        return buf.device.type
    return "ruda"


def ruda_compile_backend(
    gm: GraphModule,
    example_inputs: Any,
    *,
    options: Mapping[str, Any] | None = None,
):
    """Entry point registered under ``torch.compile(..., backend="ruda")``."""
    opts = dict(options) if options is not None else {}
    allowed_keys = {
        "native",
        "device_type",
        "min_native_ops",
        "cache_size",
        "decompositions",
        "optimize_fx",
    }
    unknown = set(opts) - allowed_keys
    if unknown:
        raise ValueError(f"unsupported ruda torch.compile options: {sorted(unknown)}")

    inferred_device = _infer_graph_device_type(gm, example_inputs)
    device_type = opts.get("device_type", inferred_device)
    default_native = "auto" if device_type == "ruda" else "off"
    native = opts.get("native", default_native)
    min_native_ops = opts.get("min_native_ops", 2)
    cache_size = opts.get("cache_size", 4)
    decompositions = opts.get("decompositions")
    optimize_fx = opts.get("optimize_fx", True)

    if type(optimize_fx) is not bool:
        raise TypeError("optimize_fx must be a bool")

    if device_type == "ruda":
        from ._compile_device import register_device_interface

        register_device_interface()

    if optimize_fx:
        gm = optimize_fx_graph(gm)

    compile_options = CompileOptions(
        capture="aot",
        native=native,
        device_type=device_type,
        min_native_ops=min_native_ops,
        cache_size=cache_size,
    )
    backend = RudaBackend(compile_options, decompositions=decompositions)
    from .compiler import _check_compiler_policy

    _check_compiler_policy(backend)
    return backend(gm, example_inputs)


def is_dynamo_backend_registered(name: str = "ruda") -> bool:
    if not hasattr(torch, "_dynamo") or not hasattr(torch._dynamo, "list_backends"):
        return False
    return name in torch._dynamo.list_backends(exclude_tags=())


def register_dynamo_backend(name: str = "ruda", *, force: bool = False):
    """Register ``ruda_compile_backend`` with TorchDynamo so ``backend="ruda"`` works."""
    if not hasattr(torch, "_dynamo") or not hasattr(torch._dynamo, "register_backend"):
        return ruda_compile_backend
    if is_dynamo_backend_registered(name) and not force:
        return ruda_compile_backend
    torch._dynamo.register_backend(compiler_fn=ruda_compile_backend, name=name)
    return ruda_compile_backend
