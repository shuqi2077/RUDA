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


def _node_tensor(node: Any) -> torch.Tensor | None:
    if not isinstance(node, Node):
        return None
    val = node.meta.get("val", node.meta.get("example_value"))
    return val if isinstance(val, torch.Tensor) else None


def _is_graph_output_arg(node: Node) -> bool:
    return any(user.op == "output" for user in node.users)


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


def _match_mul_operands(node: Node) -> tuple[Any, Any] | None:
    if (
        node.op == "call_function"
        and node.target in (operator.mul, torch.mul, torch.ops.aten.mul.Tensor)
    ) or (node.op == "call_method" and node.target == "mul"):
        if len(node.args) == 2 and not node.kwargs:
            return node.args[0], node.args[1]
    return None


def _match_add_eps(node: Any) -> tuple[Node, float] | None:
    if not isinstance(node, Node):
        return None
    if (
        node.op == "call_function"
        and node.target
        in (operator.add, torch.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
    ) or (node.op == "call_method" and node.target == "add"):
        if len(node.args) == 2 and node.kwargs.get("alpha", 1) == 1 and set(node.kwargs) <= {"alpha"}:
            lhs, rhs = node.args
            if isinstance(lhs, Node) and type(rhs) in (int, float):
                return lhs, float(rhs)
            if isinstance(rhs, Node) and type(lhs) in (int, float):
                return rhs, float(lhs)
    return None


def _match_rsqrt(node: Any) -> Node | None:
    if not isinstance(node, Node):
        return None
    if (
        node.op == "call_function"
        and node.target in (torch.rsqrt, torch.ops.aten.rsqrt.default)
        and len(node.args) == 1
        and not node.kwargs
    ) or (node.op == "call_method" and node.target == "rsqrt" and len(node.args) == 1 and not node.kwargs):
        return node.args[0] if isinstance(node.args[0], Node) else None
    return None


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
    ) and node.args == (expected_src, 2) and not node.kwargs:
        return True
    if (
        (node.op == "call_function" and node.target in (torch.square, torch.ops.aten.square.default))
        or (node.op == "call_method" and node.target == "square")
    ) and node.args == (expected_src,) and not node.kwargs:
        return True
    operands = _match_mul_operands(node)
    return operands == (expected_src, expected_src)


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
            or out_val.dtype not in (torch.float32, torch.float16, torch.bfloat16)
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
                    # work_x is used solely by `scale_node` and `sq_node` (or twice by `work_x * work_x`)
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
    """Apply safe pre-AOT FX simplifications and algebraic norm fusions."""
    gm = eliminate_redundant_layout_and_casts(gm)
    gm = fuse_algebraic_rms_norm(gm)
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
