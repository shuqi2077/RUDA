"""Structure-aware inference optimizations for Hugging Face and ``trust_remote_code`` models.

Unlike :func:`enable_transformers_fused`, which restricts replacements to exact
``transformers.models.*`` classes for training/inference parity,
:func:`optimize_transformers_inference` inspects module structure so custom
remote-code VLM/MoE models (such as ``baidu/Unlimited-OCR-2``, ``DeepSeek-V2/OCR``,
and custom ``ModuleList`` MoE decoders) execute through native RUDA fused kernels:

1. **Zero-sync ``ModuleList`` SwiGLU MoE packing & Grouped GEMM**: packs per-expert
   ``(gate_proj, up_proj, down_proj)`` or ``(w1, w3, w2)`` weights into two
   contiguous ``[E, 2*I, H]`` and ``[E, H, I]`` banks while rebinding the original
   expert parameters as views (zero extra VRAM and unchanged ``state_dict()`` keys).
   Eliminates ``tokens_per_expert.cpu().numpy()`` host stalls and collapses ~320
   per-layer launches into two ``grouped_gemm`` calls plus one fused ``silu_mul``.
2. **Structural ``RMSNorm`` (standard & Gemma ``1 + weight``), ``SwiGLU`` MLP, and
   ``RoPE`` fusion** across custom remote-code modules.
3. **$O(1)$ Sparse KV-Gather Decode & Pre-Allocated Chunked KV Cache** for
   DASH / block-sparse decoders (``Unlimited-OCR-2``), avoiding full-history
   ``k_all.float()`` casts and ``torch.cat`` reallocations at every decode step.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import inspect
import math
import os
from threading import RLock
import time
from types import FunctionType, MethodType
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class OptimizationReport:
    """Counts of structural fusions applied by :func:`optimize_transformers_inference`."""

    rms_norms: int = 0
    gemma_rms_norms: int = 0
    fp32_layernorms: int = 0
    swiglu_mlps: int = 0
    moe_blocks: int = 0
    stacked_moe_blocks: int = 0
    rotary_modules: int = 0
    sparse_decode_modules: int = 0
    chunked_kv_cache: bool = False
    native_decode_graph_hook: bool = False
    batched_ocr_hook: bool = False
    packed_swiglu_mlps: int = 0
    packed_qkv_attentions: int = 0
    fast_sdpa_modules: int = 0
    causal_mask_bypass_models: int = 0
    packed_linear_auto_tc: int = 0


_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_MLP_TRIOS = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
)
_KV_CHUNK_TOKENS = 2048
_PAGE_ROPE_2D_CAP = 8192
_TRUSTED_DECODE_INDEXING = True


@contextmanager
def _trusted_decode_index_scope():
    if not _TRUSTED_DECODE_INDEXING:
        yield
        return
    prev = os.environ.get("RUDA_TORCH_INDEX_CHECK")
    if prev == "trusted":
        yield
        return
    os.environ["RUDA_TORCH_INDEX_CHECK"] = "trusted"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("RUDA_TORCH_INDEX_CHECK", None)
        else:
            os.environ["RUDA_TORCH_INDEX_CHECK"] = prev
_DASH_ACT_CLAMP = 1.0e4
_DASH_SCORE_NEG = -1.0e9
_DASH_ENTMAX_NEG = -1.0e4
_SPARSE_DECODE_CONST_CACHE: dict[tuple[Any, int, int, int], tuple[torch.Tensor, ...]] = {}
_ROUTE_SELECT_CONST_CACHE: dict[tuple[Any, int], tuple[torch.Tensor, ...]] = {}
_BLOCK_SCORE_IDX_CACHE: dict[tuple[Any, int], tuple[torch.Tensor, torch.Tensor]] = {}
_ROTARY_2D_TABLE_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, int]] = {}
_PAGE_STEP_SCALAR_CACHE: dict[tuple[Any, int, int, int, int], tuple[torch.Tensor, ...]] = {}


def _has_hooks(module: nn.Module) -> bool:
    from torch.nn.modules import module as mod_pkg

    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or mod_pkg._global_forward_hooks
        or mod_pkg._global_forward_pre_hooks
        or mod_pkg._global_backward_hooks
        or mod_pkg._global_backward_pre_hooks
    )


def _is_plain_silu(activation: Any) -> bool:
    if activation is None:
        return False
    cls = type(activation)
    supported = (cls is nn.SiLU and not activation.inplace) or (
        cls.__name__ == "SiLUActivation"
        and cls.__module__.startswith("transformers.")
    )
    if not supported or getattr(activation.forward, "__func__", None) is not cls.forward:
        return False
    return not _has_hooks(activation)


def _is_plain_bias_free_linear(layer: Any) -> bool:
    return (
        type(layer) is nn.Linear
        and layer.bias is None
        and getattr(layer.forward, "__func__", None) is nn.Linear.forward
        and not _has_hooks(layer)
    )


def _detect_mlp_trio(module: nn.Module) -> tuple[str, str, str] | None:
    if not _is_plain_silu(getattr(module, "act_fn", None)):
        return None
    cfg = getattr(module, "config", None)
    if cfg is not None and getattr(cfg, "pretraining_tp", 1) != 1:
        return None
    for trio in _MLP_TRIOS:
        layers = [getattr(module, name, None) for name in trio]
        if all(isinstance(layer, nn.Linear) and not _has_hooks(layer) for layer in layers):
            g, u, d = layers
            if (
                g.in_features == u.in_features == d.out_features
                and g.out_features == u.out_features == d.in_features
            ):
                return trio
    return None


def _classify_rmsnorm(module: nn.Module) -> tuple[str, float] | None:
    cls = type(module)
    name = cls.__name__
    if "RMSNorm" not in name:
        return None
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
        return None
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
    if not isinstance(eps, (float, int)) or eps <= 0:
        return None
    if "Gemma" in name:
        return ("gemma", float(eps))
    try:
        src = inspect.getsource(cls.forward)
    except (OSError, TypeError):
        src = ""
    if "1.0 + self.weight" in src or "1 + self.weight" in src:
        return ("gemma", float(eps))
    return ("standard", float(eps))


def _fused_rms_norm_supported() -> bool:
    import os

    # NVRTC C++ fallback (used when RUDA_CUDA_COMPILER is unset or "nvrtc") on pre-SM80
    # GPUs miscompiles warp-shuffle reductions in `training.rms_norm`; enable fused
    # RMSNorm only when Direct-PTX (`RUDA_CUDA_COMPILER=ptx`) is active.
    return os.environ.get("RUDA_CUDA_COMPILER", "nvrtc").strip().lower() == "ptx"


def _make_standard_rms_forward(eps: float):
    def _rms_forward(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.device.type != "ruda"
            or not _fused_rms_norm_supported()
            or hidden_states.dtype not in _FLOAT_DTYPES
            or hidden_states.dtype != module.weight.dtype
        ):
            return module._ruda_opt_original_forward(hidden_states)
        from . import _training_fusion_available
        from .training import rms_norm

        x = hidden_states.contiguous()
        if _training_fusion_available:
            return rms_norm(x, module.weight, eps=eps, round_normalized=True)
        return module.weight * rms_norm(x, eps=eps)

    return _rms_forward


def _make_gemma_rms_forward(eps: float):
    def _gemma_rms_forward(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.device.type != "ruda"
            or not _fused_rms_norm_supported()
            or hidden_states.dtype not in _FLOAT_DTYPES
        ):
            return module._ruda_opt_original_forward(hidden_states)
        from .training import rms_norm

        w = module.weight
        if not torch.is_grad_enabled() and not w.requires_grad:
            cached = getattr(module, "_ruda_gemma_scale_cache", None)
            version = w._version
            if (
                cached is None
                or cached[0] != version
                or cached[1].device != w.device
            ):
                scale = (1.0 + w.float()).contiguous()
                module._ruda_gemma_scale_cache = (version, scale)
            else:
                scale = cached[1]
        else:
            scale = (1.0 + w.float()).contiguous()
        return rms_norm(hidden_states.contiguous(), scale, eps=eps)

    return _gemma_rms_forward


def _rebind_linear_group_views(
    layers: tuple[nn.Linear, ...],
    splits: tuple[int, ...],
    w_bank: torch.Tensor,
    b_bank: torch.Tensor | None,
) -> None:
    offset = 0
    for layer, size in zip(layers, splits):
        layer.weight.data = w_bank[offset : offset + size]
        if b_bank is not None and layer.bias is not None:
            layer.bias.data = b_bank[offset : offset + size]
        offset += size


def _install_linear_group_apply_hook(
    module: nn.Module,
    layer_names: tuple[str, ...],
    splits: tuple[int, ...],
    w_buf_name: str,
    b_buf_name: str,
    hook_attr: str,
) -> None:
    if hasattr(module, hook_attr):
        return
    orig_apply = module._apply
    setattr(module, hook_attr, orig_apply)

    def _group_apply(self: nn.Module, fn: Any, *args: Any, **kwargs: Any) -> nn.Module:
        wb = self._buffers.get(w_buf_name)
        if not isinstance(wb, torch.Tensor):
            return orig_apply(fn, *args, **kwargs)
        bb = self._buffers.get(b_buf_name)
        has_packed_bias = isinstance(bb, torch.Tensor)
        layers = tuple(getattr(self, name) for name in layer_names)
        placeholder = torch.empty(0, dtype=wb.dtype, device="cpu")
        for layer in layers:
            layer.weight.data = placeholder
            if has_packed_bias and layer.bias is not None:
                layer.bias.data = placeholder
        try:
            res = orig_apply(fn, *args, **kwargs)
        finally:
            new_wb = self._buffers.get(w_buf_name)
            new_bb = self._buffers.get(b_buf_name)
            if isinstance(new_wb, torch.Tensor):
                _rebind_linear_group_views(
                    layers,
                    splits,
                    new_wb,
                    new_bb if isinstance(new_bb, torch.Tensor) else None,
                )
        return res

    module._apply = MethodType(_group_apply, module)


def _pack_dense_swiglu_mlp(
    module: nn.Module,
    trio: tuple[str, str, str],
    *,
    rebind_views: bool = True,
) -> bool:
    gate_name, up_name, _ = trio
    g = getattr(module, gate_name, None)
    u = getattr(module, up_name, None)
    if not (_is_plain_linear(g) and _is_plain_linear(u)):
        return False
    if (
        g.weight.device != u.weight.device
        or g.weight.dtype != u.weight.dtype
        or g.weight.device.type == "meta"
        or (g.bias is None) != (u.bias is None)
    ):
        return False
    if g.bias is not None and (
        g.bias.device != g.weight.device
        or g.bias.dtype != g.weight.dtype
        or u.bias.device != g.weight.device
        or u.bias.dtype != g.weight.dtype
    ):
        return False
    inter = int(g.out_features)
    if inter <= 0 or int(u.out_features) != inter:
        return False
    w_bank = torch.cat((g.weight.detach(), u.weight.detach()), dim=0).contiguous()
    b_bank = (
        torch.cat((g.bias.detach(), u.bias.detach()), dim=0).contiguous()
        if g.bias is not None
        else None
    )
    if "_ruda_dense_gu_bank" in module._buffers:
        module._buffers["_ruda_dense_gu_bank"] = w_bank
    else:
        module.register_buffer("_ruda_dense_gu_bank", w_bank, persistent=False)
    if "_ruda_dense_gu_bias" in module._buffers:
        module._buffers["_ruda_dense_gu_bias"] = b_bank
    else:
        module.register_buffer("_ruda_dense_gu_bias", b_bank, persistent=False)
    if rebind_views:
        _rebind_linear_group_views((g, u), (inter, inter), w_bank, b_bank)
        _install_linear_group_apply_hook(
            module,
            (gate_name, up_name),
            (inter, inter),
            "_ruda_dense_gu_bank",
            "_ruda_dense_gu_bias",
            "_ruda_opt_gu_original_apply",
        )
    return True


def _make_swiglu_mlp_forward(trio: tuple[str, str, str]):
    gate_name, up_name, down_name = trio

    def _mlp_forward(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        allow_cpu_test = bool(getattr(module, "_ruda_allow_cpu_packed_test", False))
        if (
            (hidden_states.device.type != "ruda" and not allow_cpu_test)
            or hidden_states.dtype not in _FLOAT_DTYPES
            or not _is_plain_silu(module.act_fn)
        ):
            return module._ruda_opt_original_forward(hidden_states)

        g = getattr(module, gate_name)
        u = getattr(module, up_name)
        gu_bank = module._buffers.get("_ruda_dense_gu_bank")
        if (
            isinstance(gu_bank, torch.Tensor)
            and not torch.is_grad_enabled()
            and gu_bank.device == hidden_states.device
            and gu_bank.dtype == hidden_states.dtype
            and (
                not hasattr(module, "_ruda_opt_gu_original_apply")
                or g.weight.data_ptr() == gu_bank.data_ptr()
            )
        ):
            gu_bias = module._buffers.get("_ruda_dense_gu_bias")
            gu = F.linear(
                hidden_states,
                gu_bank,
                gu_bias if isinstance(gu_bias, torch.Tensor) else None,
            )
            inter = g.out_features
            gate = gu[..., :inter]
            up = gu[..., inter:]
            if hidden_states.device.type == "ruda":
                from .training import silu_mul

                hidden = silu_mul(gate.contiguous(), up.contiguous())
            else:
                hidden = F.silu(gate) * up
            return getattr(module, down_name)(hidden)

        if hidden_states.device.type != "ruda":
            return module._ruda_opt_original_forward(hidden_states)
        from .training import silu_mul

        gate = g(hidden_states)
        up = u(hidden_states)
        if gate.shape == up.shape and gate.dtype == up.dtype and gate.device == up.device:
            hidden = silu_mul(gate.contiguous(), up.contiguous())
        else:
            hidden = module.act_fn(gate) * up
        return getattr(module, down_name)(hidden)

    return _mlp_forward


def _pack_dense_qkv_attention(
    module: nn.Module,
    *,
    rebind_views: bool = True,
) -> bool:
    if (
        hasattr(module, "_ruda_qkv_packed_installed")
        or hasattr(module, "_dash_decode_forward")
        or hasattr(module, "dash_router")
    ):
        return False
    q = getattr(module, "q_proj", None)
    k = getattr(module, "k_proj", None)
    v = getattr(module, "v_proj", None)
    if not (_is_plain_linear(q) and _is_plain_linear(k) and _is_plain_linear(v)):
        return False
    if not (q.in_features == k.in_features == v.in_features):
        return False
    dev, dt = q.weight.device, q.weight.dtype
    if (
        dev.type == "meta"
        or k.weight.device != dev
        or v.weight.device != dev
        or k.weight.dtype != dt
        or v.weight.dtype != dt
    ):
        return False
    dq, dk, dv = int(q.out_features), int(k.out_features), int(v.out_features)
    if dq <= 0 or dk <= 0 or dv <= 0:
        return False
    biases = (q.bias, k.bias, v.bias)
    if all(b is None for b in biases):
        bias_mode = "none"
        b_bank = None
    elif all(
        isinstance(b, torch.Tensor) and b.device == dev and b.dtype == dt for b in biases
    ):
        bias_mode = "packed"
        b_bank = torch.cat([b.detach() for b in biases if b is not None], dim=0).contiguous()
    elif all(
        b is None or (isinstance(b, torch.Tensor) and b.device == dev and b.dtype == dt)
        for b in biases
    ):
        bias_mode = "mixed"
        b_bank = None
    else:
        return False

    w_bank = torch.cat((q.weight.detach(), k.weight.detach(), v.weight.detach()), dim=0).contiguous()
    if "_ruda_qkv_bank" in module._buffers:
        module._buffers["_ruda_qkv_bank"] = w_bank
    else:
        module.register_buffer("_ruda_qkv_bank", w_bank, persistent=False)
    if "_ruda_qkv_bias" in module._buffers:
        module._buffers["_ruda_qkv_bias"] = b_bank
    else:
        module.register_buffer("_ruda_qkv_bias", b_bank, persistent=False)

    splits = (dq, dk, dv)
    if rebind_views:
        _rebind_linear_group_views((q, k, v), splits, w_bank, b_bank)
        _install_linear_group_apply_hook(
            module,
            ("q_proj", "k_proj", "v_proj"),
            splits,
            "_ruda_qkv_bank",
            "_ruda_qkv_bias",
            "_ruda_opt_qkv_original_apply",
        )

    dq_end = dq
    dk_end = dq + dk
    rebound = bool(rebind_views)

    def _x_ver(t: torch.Tensor) -> int:
        return -1 if t.is_inference() else t._version

    def _q_forward(proj: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        allow_cpu_test = bool(getattr(module, "_ruda_allow_cpu_packed_test", False))
        wb = module._buffers.get("_ruda_qkv_bank")
        if (
            isinstance(wb, torch.Tensor)
            and (x.device.type == "ruda" or allow_cpu_test)
            and not torch.is_grad_enabled()
            and wb.device == x.device
            and wb.dtype == x.dtype
            and (not rebound or q.weight.data_ptr() == wb.data_ptr())
        ):
            bb = module._buffers.get("_ruda_qkv_bias")
            qkv = F.linear(
                x,
                wb,
                bb if (bias_mode == "packed" and isinstance(bb, torch.Tensor)) else None,
            )
            q_out = qkv[..., :dq_end]
            k_out = qkv[..., dq_end:dk_end]
            v_out = qkv[..., dk_end:]
            if bias_mode == "mixed":
                if q.bias is not None:
                    q_out = q_out + q.bias
                if k.bias is not None:
                    k_out = k_out + k.bias
                if v.bias is not None:
                    v_out = v_out + v.bias
            module._ruda_ephemeral_kv = (x.data_ptr(), x.shape, _x_ver(x), k_out, v_out)
            return q_out
        module._ruda_ephemeral_kv = None
        return F.linear(x, proj.weight, proj.bias)

    def _k_forward(proj: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        slot = getattr(module, "_ruda_ephemeral_kv", None)
        if (
            slot is not None
            and slot[3] is not None
            and not torch.is_grad_enabled()
            and slot[0] == x.data_ptr()
            and slot[1] == x.shape
            and slot[2] == _x_ver(x)
        ):
            k_out = slot[3]
            module._ruda_ephemeral_kv = (slot[0], slot[1], slot[2], None, slot[4])
            return k_out
        return F.linear(x, proj.weight, proj.bias)

    def _v_forward(proj: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        slot = getattr(module, "_ruda_ephemeral_kv", None)
        module._ruda_ephemeral_kv = None
        if (
            slot is not None
            and slot[4] is not None
            and not torch.is_grad_enabled()
            and slot[0] == x.data_ptr()
            and slot[1] == x.shape
            and slot[2] == _x_ver(x)
        ):
            return slot[4]
        return F.linear(x, proj.weight, proj.bias)

    q._ruda_opt_original_forward = q.forward
    k._ruda_opt_original_forward = k.forward
    v._ruda_opt_original_forward = v.forward
    q.forward = MethodType(_q_forward, q)
    k.forward = MethodType(_k_forward, k)
    v.forward = MethodType(_v_forward, v)
    module._ruda_qkv_packed_installed = True
    return True


_RUDA_FLASH_SDPA_NAME = "ruda_flash_sdpa"
_RUDA_FLASH_SDPA_LOCK = RLock()


def _ensure_ruda_flash_sdpa_registered() -> str | None:
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    except Exception:
        return None
    with _RUDA_FLASH_SDPA_LOCK:
        if (
            _RUDA_FLASH_SDPA_NAME in ALL_ATTENTION_FUNCTIONS
            and _RUDA_FLASH_SDPA_NAME in ALL_MASK_ATTENTION_FUNCTIONS
        ):
            return _RUDA_FLASH_SDPA_NAME

        base_sdpa = ALL_ATTENTION_FUNCTIONS.get("sdpa")
        base_eager = ALL_ATTENTION_FUNCTIONS.get("eager")
        base_mask = ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
        if base_sdpa is None or base_mask is None:
            return None

        def _ruda_flash_sdpa_attention(
            module: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attention_mask: torch.Tensor | None,
            dropout: float = 0.0,
            scaling: float | None = None,
            is_causal: bool | None = None,
            **kwargs: Any,
        ):
            if kwargs.get("output_attentions", False) or kwargs.get("head_mask") is not None:
                fallback = base_eager if base_eager is not None else base_sdpa
                return fallback(
                    module,
                    query,
                    key,
                    value,
                    attention_mask,
                    dropout=dropout,
                    scaling=scaling,
                    **kwargs,
                )
            if (
                query.device.type != "ruda"
                or query.ndim != 4
                or key.ndim != 4
                or value.ndim != 4
                or kwargs.get("softcap") is not None
            ):
                return base_sdpa(
                    module,
                    query,
                    key,
                    value,
                    attention_mask,
                    dropout=dropout,
                    scaling=scaling,
                    is_causal=is_causal,
                    **kwargs,
                )
            if attention_mask is not None:
                if attention_mask.ndim == 4:
                    attention_mask = attention_mask[..., : key.shape[-2]]
                causal = False
            elif is_causal is not None:
                causal = bool(is_causal)
            else:
                causal = bool(getattr(module, "is_causal", True)) and query.shape[-2] > 1

            req_window = kwargs.get("sliding_window")
            if req_window is None:
                req_window = getattr(module, "sliding_window", None)
            window_arg = (
                int(req_window)
                if (
                    attention_mask is None
                    and causal
                    and isinstance(req_window, int)
                    and not isinstance(req_window, bool)
                    and req_window > 0
                )
                else None
            )
            enable_gqa = query.shape[1] != key.shape[1]
            offset = key.shape[-2] - query.shape[-2]
            if causal and offset != 0:
                from .block_attention import block_scaled_dot_product_attention

                w_pair = (window_arg - 1, 0) if window_arg is not None else None
                out = block_scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=dropout,
                    is_causal=True,
                    scale=scaling,
                    enable_gqa=enable_gqa,
                    causal_offset=offset,
                    window_size=w_pair,
                )
            else:
                from .attention import scaled_dot_product_attention

                out = scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attention_mask,
                    dropout_p=dropout,
                    is_causal=causal,
                    scale=scaling,
                    enable_gqa=enable_gqa,
                    window_size=window_arg,
                )
            return out.transpose(1, 2).contiguous(), None

        def _ruda_flash_sdpa_mask(*args: Any, **kwargs: Any):
            cache_pos = kwargs.get("cache_position")
            kv_len = kwargs.get("kv_length")
            kv_off = kwargs.get("kv_offset", 0)
            attn_m = kwargs.get("attention_mask")
            if (
                isinstance(cache_pos, torch.Tensor)
                and cache_pos.device.type == "ruda"
                and not torch.is_grad_enabled()
                and kv_off == 0
                and isinstance(kv_len, int)
                and cache_pos.ndim == 1
                and cache_pos.shape[0] == kv_len
                and kwargs.get("and_mask_function") is None
                and kwargs.get("or_mask_function") is None
            ):
                if attn_m is None:
                    return None
                if (
                    isinstance(attn_m, torch.Tensor)
                    and attn_m.ndim == 2
                    and attn_m.shape[1] >= kv_len
                    and bool(attn_m[:, :kv_len].all())
                ):
                    return None
            return base_mask(*args, **kwargs)

        if _RUDA_FLASH_SDPA_NAME not in ALL_MASK_ATTENTION_FUNCTIONS:
            AttentionMaskInterface.register(_RUDA_FLASH_SDPA_NAME, _ruda_flash_sdpa_mask)
        if _RUDA_FLASH_SDPA_NAME not in ALL_ATTENTION_FUNCTIONS:
            AttentionInterface.register(_RUDA_FLASH_SDPA_NAME, _ruda_flash_sdpa_attention)
        return _RUDA_FLASH_SDPA_NAME


def _install_decoder_causal_mask_bypass(backbone: nn.Module) -> bool:
    if hasattr(backbone, "_ruda_opt_original_backbone_forward") or _has_hooks(backbone):
        return False
    cfg = getattr(backbone, "config", None)
    layers = getattr(backbone, "layers", None)
    if cfg is None or not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        return False
    if getattr(cfg, "is_encoder_decoder", False) or getattr(backbone, "is_causal", True) is False:
        return False
    try:
        sig = inspect.signature(backbone.forward)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if "input_ids" not in params or "attention_mask" not in params:
        return False
    param_names = list(params.keys())
    orig_forward = backbone.forward
    backbone._ruda_opt_original_backbone_forward = orig_forward

    def _backbone_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        if torch.is_grad_enabled():
            return orig_forward(*args, **kwargs)

        # Resolve key arguments without disturbing caller ordering.
        bound_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        bound_embeds = kwargs.get("inputs_embeds")
        if bound_embeds is None and "inputs_embeds" in param_names:
            e_idx = param_names.index("inputs_embeds")
            if e_idx < len(args):
                bound_embeds = args[e_idx]
        probe = bound_ids if isinstance(bound_ids, torch.Tensor) else bound_embeds
        if not isinstance(probe, torch.Tensor) or probe.device.type != "ruda":
            return orig_forward(*args, **kwargs)

        if kwargs.get("output_attentions", False):
            return orig_forward(*args, **kwargs)

        past_kv = kwargs.get("past_key_values")
        if past_kv is None and "past_key_values" in param_names:
            p_idx = param_names.index("past_key_values")
            if p_idx < len(args):
                past_kv = args[p_idx]
        if past_kv is not None:
            get_seq = getattr(past_kv, "get_seq_length", None)
            if not callable(get_seq) or int(get_seq()) != 0:
                return orig_forward(*args, **kwargs)

        pos_ids = kwargs.get("position_ids")
        if pos_ids is None and "position_ids" in param_names:
            pos_idx = param_names.index("position_ids")
            if pos_idx < len(args):
                pos_ids = args[pos_idx]
        if pos_ids is not None:
            return orig_forward(*args, **kwargs)

        m_idx = param_names.index("attention_mask") if "attention_mask" in param_names else -1
        has_pos_mask = 0 <= m_idx < len(args)
        attn_m = args[m_idx] if has_pos_mask else kwargs.get("attention_mask")
        can_bypass = False
        if attn_m is None:
            can_bypass = True
        elif isinstance(attn_m, torch.Tensor) and attn_m.ndim == 2 and attn_m.numel() > 0:
            can_bypass = bool(attn_m.all())

        if not can_bypass:
            return orig_forward(*args, **kwargs)

        layer_types = getattr(self.config, "layer_types", None)
        bypass_value: Any
        if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
            bypass_value = {lt: None for lt in set(layer_types)}
        else:
            bypass_value = None

        if has_pos_mask:
            new_args = list(args)
            new_args[m_idx] = bypass_value
            return orig_forward(*new_args, **kwargs)
        new_kwargs = dict(kwargs)
        new_kwargs["attention_mask"] = bypass_value
        return orig_forward(*args, **new_kwargs)

    backbone.forward = MethodType(_backbone_forward, backbone)
    return True


def _detect_modulelist_moe(
    module: nn.Module,
) -> tuple[nn.ModuleList, tuple[str, str, str]] | None:
    if getattr(module, "ep_size", 1) != 1:
        return None
    experts = getattr(module, "experts", None)
    if not isinstance(experts, nn.ModuleList) or len(experts) == 0:
        return None
    if not callable(getattr(module, "moe_infer", None)):
        return None
    first = experts[0]
    if not isinstance(first, nn.Module):
        return None
    trio = None
    for candidate in _MLP_TRIOS:
        if all(_is_plain_bias_free_linear(getattr(first, n, None)) for n in candidate):
            trio = candidate
            break
    if trio is None:
        return None
    g0, u0, d0 = (getattr(first, n) for n in trio)
    expected_shapes = (
        tuple(g0.weight.shape),
        tuple(u0.weight.shape),
        tuple(d0.weight.shape),
    )
    if (
        expected_shapes[0] != expected_shapes[1]
        or expected_shapes[2] != (expected_shapes[0][1], expected_shapes[0][0])
    ):
        return None
    for expert in experts:
        if not isinstance(expert, nn.Module) or _has_hooks(expert):
            return None
        if not _is_plain_silu(getattr(expert, "act_fn", None)):
            return None
        layers = [getattr(expert, n, None) for n in trio]
        if not all(_is_plain_bias_free_linear(layer) for layer in layers):
            return None
        if tuple(tuple(layer.weight.shape) for layer in layers) != expected_shapes:
            return None
    return experts, trio


def _rebind_expert_views(
    experts: nn.ModuleList,
    trio: tuple[str, str, str],
    gate_up_bank: torch.Tensor,
    down_bank: torch.Tensor,
) -> None:
    gate_name, up_name, down_name = trio
    inter = down_bank.shape[2]
    for idx, expert in enumerate(experts):
        getattr(expert, gate_name).weight.data = gate_up_bank[idx, :inter]
        getattr(expert, up_name).weight.data = gate_up_bank[idx, inter:]
        getattr(expert, down_name).weight.data = down_bank[idx]


def _install_moe_apply_hook(
    module: nn.Module,
    trio: tuple[str, str, str],
) -> None:
    if hasattr(module, "_ruda_opt_original_apply"):
        return
    orig_apply = module._apply
    module._ruda_opt_original_apply = orig_apply
    gate_name, up_name, down_name = trio

    def _moe_apply(self: nn.Module, fn: Any, *args: Any, **kwargs: Any) -> nn.Module:
        gu = self._buffers.get("_ruda_gate_up_bank")
        dn = self._buffers.get("_ruda_down_bank")
        if not isinstance(gu, torch.Tensor) or not isinstance(dn, torch.Tensor):
            return orig_apply(fn, *args, **kwargs)

        # Point individual expert Parameter.data at a shared 0-element placeholder
        # during `_apply` so `.cuda()` / `.to(...)` transfers only the two contiguous
        # packed banks instead of allocating 3*E separate per-expert buffers.
        placeholder = torch.empty(0, dtype=gu.dtype, device="cpu")
        for expert in self.experts:
            getattr(expert, gate_name).weight.data = placeholder
            getattr(expert, up_name).weight.data = placeholder
            getattr(expert, down_name).weight.data = placeholder
        try:
            res = orig_apply(fn, *args, **kwargs)
        finally:
            new_gu = self._buffers.get("_ruda_gate_up_bank")
            new_dn = self._buffers.get("_ruda_down_bank")
            if isinstance(new_gu, torch.Tensor) and isinstance(new_dn, torch.Tensor):
                self._ruda_packed_moe_banks = (new_gu, new_dn)
                _rebind_expert_views(self.experts, trio, new_gu, new_dn)
        return res

    module._apply = MethodType(_moe_apply, module)


def _ensure_packed_moe_banks(
    module: nn.Module,
    trio: tuple[str, str, str],
    *,
    rebind_views: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``ModuleList`` expert weights into ``[E, 2*I, H]`` and ``[E, H, I]`` banks.

    When ``rebind_views=True``, each expert's ``Parameter.data`` is rebound as a
    slice view into the packed tensor so the original per-expert buffers are freed
    (zero net extra VRAM) while ``state_dict()`` keys and shapes remain identical.
    Non-persistent buffers plus a ``_apply`` hook preserve single-allocation bank
    transfers across subsequent ``.cuda()`` / ``.to(...)`` calls.
    """
    experts: nn.ModuleList = module.experts
    gate_name, up_name, down_name = trio
    first_w = getattr(experts[0], gate_name).weight
    dev, dt = first_w.device, first_w.dtype
    buf_gu = module._buffers.get("_ruda_gate_up_bank")
    buf_dn = module._buffers.get("_ruda_down_bank")
    if (
        isinstance(buf_gu, torch.Tensor)
        and isinstance(buf_dn, torch.Tensor)
        and buf_gu.device == dev
        and buf_gu.dtype == dt
    ):
        banks = (buf_gu, buf_dn)
        module._ruda_packed_moe_banks = banks
        return banks

    cached = getattr(module, "_ruda_packed_moe_banks", None)
    if (
        cached is not None
        and cached[0].device == dev
        and cached[0].dtype == dt
    ):
        return cached

    num_experts = len(experts)
    inter, hidden = first_w.shape
    gate_up_bank = torch.empty((num_experts, 2 * inter, hidden), device=dev, dtype=dt)
    down_bank = torch.empty((num_experts, hidden, inter), device=dev, dtype=dt)

    with torch.no_grad():
        for idx, expert in enumerate(experts):
            gw = getattr(expert, gate_name).weight
            uw = getattr(expert, up_name).weight
            dw = getattr(expert, down_name).weight
            gate_up_bank[idx, :inter].copy_(gw)
            gate_up_bank[idx, inter:].copy_(uw)
            down_bank[idx].copy_(dw)
            if rebind_views:
                gw.data = gate_up_bank[idx, :inter]
                uw.data = gate_up_bank[idx, inter:]
                dw.data = down_bank[idx]

    if rebind_views:
        module.register_buffer("_ruda_gate_up_bank", gate_up_bank, persistent=False)
        module.register_buffer("_ruda_down_bank", down_bank, persistent=False)
        _install_moe_apply_hook(module, trio)

    banks = (gate_up_bank, down_bank)
    module._ruda_packed_moe_banks = banks
    return banks


def _grouped_moe_execute(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_bank: torch.Tensor,
    down_bank: torch.Tensor,
) -> torch.Tensor:
    """Device-only grouped MoE execution without any ``.cpu()`` synchronization."""
    tokens, hidden = x.shape
    if tokens == 0:
        return torch.zeros_like(x)
    slots = topk_ids.shape[1]
    inter = down_bank.shape[2]
    dtype = gate_up_bank.dtype

    if tokens == 1:
        expanded = x.expand(slots, hidden)
    else:
        expanded = x[:, None, :].expand(tokens, slots, hidden).reshape(-1, hidden)
    if expanded.dtype != dtype:
        expanded = expanded.to(dtype)
    expanded = expanded.contiguous()

    flat_ids = topk_ids.reshape(-1)
    if flat_ids.dtype not in (torch.int32, torch.int64):
        flat_ids = flat_ids.to(torch.int64)
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()

    if x.device.type == "ruda":
        from .blas import grouped_gemm
        from .training import silu_mul

        gate_up = grouped_gemm(expanded, gate_up_bank, flat_ids, strategy="auto")
        gate, up = gate_up.split(inter, dim=-1)
        activated = silu_mul(gate.contiguous(), up.contiguous())
        routed = grouped_gemm(activated, down_bank, flat_ids, strategy="auto")
    else:
        # Host/reference fallback preserving exact mathematics for CPU contract tests.
        sel_gu = gate_up_bank.index_select(0, flat_ids.long())
        gate_up = torch.bmm(sel_gu, expanded.unsqueeze(-1)).squeeze(-1)
        gate, up = gate_up.split(inter, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        sel_d = down_bank.index_select(0, flat_ids.long())
        routed = torch.bmm(sel_d, activated.unsqueeze(-1)).squeeze(-1)

    if tokens == 1:
        w = topk_weight if topk_weight.dtype == torch.float32 else topk_weight.float()
        r = routed if routed.dtype == torch.float32 else routed.float()
        weighted = torch.matmul(w, r)
    else:
        weighted = (
            routed.view(tokens, slots, hidden).to(topk_weight.dtype)
            * topk_weight.unsqueeze(-1)
        ).sum(dim=1)
    return weighted if weighted.dtype == x.dtype else weighted.to(x.dtype)


def _make_moe_infer(trio: tuple[str, str, str], *, rebind_views: bool):
    @torch.no_grad()
    def _fast_moe_infer(
        module: nn.Module,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weight: torch.Tensor,
    ) -> torch.Tensor:
        if (
            x.ndim != 2
            or topk_ids.ndim != 2
            or topk_weight.shape != topk_ids.shape
            or topk_ids.shape[0] != x.shape[0]
            or x.dtype not in _FLOAT_DTYPES
            or getattr(module, "ep_size", 1) != 1
        ):
            return module._ruda_opt_original_moe_infer(x, topk_ids, topk_weight)
        if x.device.type != "ruda" and not getattr(module, "_ruda_allow_cpu_grouped_test", False):
            return module._ruda_opt_original_moe_infer(x, topk_ids, topk_weight)
        gate_up_bank, down_bank = _ensure_packed_moe_banks(
            module, trio, rebind_views=rebind_views
        )
        return _grouped_moe_execute(x, topk_ids, topk_weight, gate_up_bank, down_bank)

    return _fast_moe_infer


def sparse_kv_gather_decode_attend(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    topi: torch.Tensor,
    bias: torch.Tensor,
    valid: torch.Tensor,
    q_pos: torch.Tensor,
    block_size: int,
    local_window: int,
    scale: float,
    *,
    fallback_fn: Any = None,
) -> torch.Tensor:
    """$O(1)$ constant-window sparse KV gather for DASH ``Lq == 1`` decode steps.

    Matches ``_decode_attend`` in ``baidu/Unlimited-OCR-2`` exactly while reading
    only the ``<= K * block_size + local_window`` selected/local KV slots instead of
    converting and multiplying the entire ``[B, H_kv, S, D]`` history in FP32.
    """
    bsz, heads, lq, _ = q.shape
    seq_len = k_all.shape[2]
    num_remote = topi.shape[-1]
    sub_len = num_remote * block_size + local_window

    if bsz != 1 or lq != 1 or seq_len <= sub_len:
        if fallback_fn is not None:
            return fallback_fn(
                q, k_all, v_all, topi, bias, valid, q_pos, block_size, local_window, scale
            )
        # Standalone reference when S <= sub_len.
        kpos = torch.arange(seq_len, device=q.device)
        mask_neg = -1.0e9
        src = torch.where(valid, bias, bias.new_full((), mask_neg))
        nblk = (seq_len + block_size - 1) // block_size
        blk = torch.full((bsz, lq, nblk), mask_neg, device=q.device, dtype=torch.float32)
        blk = blk.scatter(-1, topi.long(), src.float())
        base = blk.index_select(-1, kpos // block_size)
        qp = q_pos[:, :, None]
        causal = kpos[None, None, :] <= qp
        local = causal & (kpos[None, None, :] > (qp - local_window))
        keep = causal & (local | (base > mask_neg * 0.5))
        m = torch.where(local, torch.zeros_like(base), base).masked_fill(~keep, float("-inf"))
        kk, vv = k_all.float(), v_all.float()
        if kk.shape[1] != heads:
            rep = heads // kk.shape[1]
            kk = kk.repeat_interleave(rep, dim=1)
            vv = vv.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q.float(), kk.transpose(-1, -2)) * scale + m[:, None]
        return torch.matmul(torch.softmax(scores, dim=-1), vv)

    device = q.device
    cache_key = (device, block_size, local_window, num_remote)
    cached_consts = _SPARSE_DECODE_CONST_CACHE.get(cache_key)
    if cached_consts is None:
        block_offs = torch.arange(block_size, device=device, dtype=torch.int64).unsqueeze(0)
        local_offs = torch.arange(-(local_window - 1), 1, device=device, dtype=torch.int64)
        neg_inf_remote = torch.full(
            (num_remote, block_size), float("-inf"), device=device, dtype=torch.float32
        )
        zeros_local = torch.zeros((local_window,), device=device, dtype=torch.float32)
        neg_inf_local = torch.full(
            (local_window,), float("-inf"), device=device, dtype=torch.float32
        )
        zero_i64 = torch.zeros((), device=device, dtype=torch.int64)
        cached_consts = (
            block_offs,
            local_offs,
            neg_inf_remote,
            zeros_local,
            neg_inf_local,
            zero_i64,
        )
        _SPARSE_DECODE_CONST_CACHE[cache_key] = cached_consts
    block_offs, local_offs, neg_inf_remote, zeros_local, neg_inf_local, zero_i64 = cached_consts

    qp_raw = q_pos[0, 0]
    qp = qp_raw if qp_raw.dtype == torch.int64 else qp_raw.to(torch.int64)
    local_cutoff = qp - local_window

    # 1. Remote blocks & 2. Local window: validate bounds once across combined positions.
    topi_row = topi[0, 0]
    topi_i64 = topi_row if topi_row.dtype == torch.int64 else topi_row.to(torch.int64)
    remote_pos = topi_i64[:, None] * block_size + block_offs  # [K, BS]
    local_pos = qp + local_offs  # [LW]
    remote_len = num_remote * block_size

    all_pos = torch.cat((remote_pos.reshape(-1), local_pos), dim=0)
    in_bounds = (all_pos >= zero_i64) & (all_pos < seq_len)
    gather_idx = torch.where(in_bounds, all_pos, zero_i64)

    remote_keep = (
        valid[0, 0][:, None]
        & in_bounds[:remote_len].view(num_remote, block_size)
        & (remote_pos <= local_cutoff)
    )
    bias_row = bias[0, 0]
    bias_f32 = bias_row if bias_row.dtype == torch.float32 else bias_row.float()
    remote_bias = torch.where(
        remote_keep,
        bias_f32[:, None].expand(num_remote, block_size),
        neg_inf_remote,
    ).reshape(-1)
    local_bias = torch.where(in_bounds[remote_len:], zeros_local, neg_inf_local)
    sub_mask = torch.cat((remote_bias, local_bias), dim=0)

    kv_heads = k_all.shape[1]
    dim = q.shape[3]
    if heads % kv_heads == 0:
        rep = heads // kv_heads
        kk = k_all.index_select(2, gather_idx).float().squeeze(0)  # [H_kv, sub_len, D]
        vv = v_all.index_select(2, gather_idx).float().squeeze(0)  # [H_kv, sub_len, D]
        qf = q.float().reshape(kv_heads, rep, dim)
        scores = torch.bmm(qf, kk.transpose(1, 2)) * scale + sub_mask.view(1, 1, sub_len)
        probs = torch.softmax(scores, dim=-1)
        return torch.bmm(probs, vv).reshape(1, heads, 1, dim)

    kk = k_all.index_select(2, gather_idx).float()
    vv = v_all.index_select(2, gather_idx).float()
    scores = torch.matmul(q.float(), kk.transpose(-1, -2)) * scale + sub_mask.view(1, 1, 1, sub_len)
    return torch.matmul(torch.softmax(scores, dim=-1), vv)


def _is_plain_linear(layer: Any) -> bool:
    return (
        type(layer) is nn.Linear
        and getattr(layer.forward, "__func__", None) is nn.Linear.forward
        and not _has_hooks(layer)
    )


def _apply_fast_half_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    fallback_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        q.device.type == "ruda"
        and q.ndim == 4
        and k.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and q.dtype in _FLOAT_DTYPES
        and q.shape[3] > 0
        and q.shape[3] % 2 == 0
        and (q.shape[0], q.shape[2], q.shape[3]) == (k.shape[0], k.shape[2], k.shape[3])
        and cos.shape == sin.shape
        and cos.shape[0] in (1, q.shape[0])
        and cos.shape[1] in (1, q.shape[2])
        and cos.shape[2] == q.shape[3]
        and not cos.requires_grad
        and not sin.requires_grad
        and all(
            v.device == q.device and v.dtype == q.dtype and not v.is_neg() and not v.is_conj()
            for v in (q, k, cos, sin)
        )
    ):
        from . import _training_fusion_available

        if _training_fusion_available:
            from .rotary import apply_rotary_pos_emb

            return apply_rotary_pos_emb(q, k, cos, sin)
    return fallback_fn(q, k, cos, sin)


def _get_rotary_2d_table(
    rot2d: Any,
    device: torch.device,
    dtype: torch.dtype,
    cap_tok: int = _PAGE_ROPE_2D_CAP,
) -> tuple[tuple[Any, ...], torch.Tensor, torch.Tensor, int] | None:
    pm = int(getattr(rot2d, "page_mod", 0) or 0)
    if not (0 < pm <= 8):
        return None
    inv_tok = getattr(rot2d, "inv_tok", None)
    inv_page = getattr(rot2d, "inv_page", None)
    dim = int(getattr(rot2d, "dim", 0) or 0)
    n_tok = int(getattr(rot2d, "n_tok", 0) or 0)
    page_pairs = int(getattr(rot2d, "page_pairs", 0) or 0)
    if (
        not isinstance(inv_tok, torch.Tensor)
        or not isinstance(inv_page, torch.Tensor)
        or dim <= 0
        or (n_tok + page_pairs) * 2 != dim
    ):
        return None
    key = (
        device,
        dtype,
        dim,
        n_tok,
        page_pairs,
        float(getattr(rot2d, "base_tok", 0.0)),
        float(getattr(rot2d, "base_page", 0.0)),
        str(getattr(rot2d, "tok_freq_mode", "")),
        pm,
    )
    cached = _ROTARY_2D_TABLE_CACHE.get(key)
    if cached is not None and cached[2] >= cap_tok:
        return key, cached[0], cached[1], cached[2]

    t = torch.arange(cap_tok, device=device, dtype=torch.float32)[None, :, None]
    p = torch.arange(pm, device=device, dtype=torch.float32)[:, None, None]
    a_tok = (t * inv_tok.to(device).float()[None, None, :]).expand(pm, cap_tok, -1)
    a_page = (p * inv_page.to(device).float()[None, None, :]).expand(pm, cap_tok, -1)
    ang = torch.cat((a_tok, a_page), dim=-1)
    emb = torch.cat((ang, ang), dim=-1).reshape(pm * cap_tok, dim)
    cos_flat = emb.cos().to(dtype=dtype).contiguous()
    sin_flat = emb.sin().to(dtype=dtype).contiguous()
    _ROTARY_2D_TABLE_CACHE[key] = (cos_flat, sin_flat, cap_tok)
    return key, cos_flat, sin_flat, cap_tok


def _fast_page2d_step_rope(
    attn: Any,
    idx: Any,
    router: Any,
    dtype: torch.dtype,
    device: torch.device,
    past_kv: Any,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None] | None:
    if getattr(attn, "main_rope_mode", None) != "page2d":
        return None
    rot_main = getattr(attn, "rotary_emb_2d_main", None)
    if rot_main is None or idx is None:
        return None
    main_tbl = _get_rotary_2d_table(rot_main, device, dtype)
    if main_tbl is None:
        return None
    st_map = getattr(past_kv, "_page_rope_state", None)
    st = st_map.get(attn.layer_idx) if isinstance(st_map, dict) else None
    ids = getattr(attn, "_sparse_source_input_ids", None)
    if (
        not isinstance(st, dict)
        or not isinstance(ids, torch.Tensor)
        or ids.ndim != 2
        or ids.shape[0] != 1
        or ids.shape[1] < 1
    ):
        return None
    pf_cnt = st.get("pf_cnt")
    if not isinstance(pf_cnt, torch.Tensor) or pf_cnt.ndim != 2 or pf_cnt.shape[0] != 1:
        return None

    pf_ptr = pf_cnt.data_ptr()
    n_pg = int(st["n_pg"])
    page_tok_id = int(idx.page_token_id)
    main_key, main_cos_flat, main_sin_flat, cap_tok = main_tbl
    pm = int(rot_main.page_mod)

    step_cache = getattr(past_kv, "_ruda_step_rope", None)
    if (
        step_cache is not None
        and step_cache[0] == id(ids)
        and step_cache[1] == pf_ptr
        and step_cache[2] == n_pg
        and step_cache[3] == page_tok_id
    ):
        next_tok, next_page, pe_map = step_cache[4], step_cache[5], step_cache[6]
        st["tok"] = next_tok
        st["page"] = next_page
    else:
        s_key = (device, page_tok_id, n_pg, pm, cap_tok)
        scalars = _PAGE_STEP_SCALAR_CACHE.get(s_key)
        if scalars is None:
            scalars = (
                torch.tensor(page_tok_id, device=device, dtype=torch.int64),
                torch.zeros((), device=device, dtype=torch.int64),
                torch.ones((), device=device, dtype=torch.int64),
                torch.tensor(max(n_pg - 1, 0), device=device, dtype=torch.int64),
                torch.tensor(cap_tok - 1, device=device, dtype=torch.int64),
                torch.tensor(pm, device=device, dtype=torch.int64),
                torch.tensor(cap_tok, device=device, dtype=torch.int64),
            )
            _PAGE_STEP_SCALAR_CACHE[s_key] = scalars
        page_tok_t, zero_i64, one_i64, max_pg_t, max_tok_t, pm_t, cap_t = scalars

        new_id = ids[0, -1:]
        if new_id.device != device:
            new_id = new_id.to(device)
        if new_id.dtype != torch.int64:
            new_id = new_id.to(torch.int64)
        is_pg = new_id == page_tok_t
        next_page = torch.where(is_pg, (st["page"] + one_i64).clamp(max=max_pg_t), st["page"])
        pg_idx = next_page.clamp(min=zero_i64)
        pg_start = pf_cnt[0].index_select(0, pg_idx)
        next_tok = torch.where(is_pg, pg_start, st["tok"] + one_i64)
        st["page"] = next_page
        st["tok"] = next_tok
        pe_map: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        past_kv._ruda_step_rope = (
            id(ids),
            pf_ptr,
            n_pg,
            page_tok_id,
            next_tok,
            next_page,
            pe_map,
        )

    def _lookup(
        tbl_key: tuple[Any, ...],
        cos_flat: torch.Tensor,
        sin_flat: torch.Tensor,
        mod_pm: int,
        mod_cap: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hit = pe_map.get(tbl_key)
        if hit is not None:
            return hit
        sk = (device, page_tok_id, n_pg, mod_pm, mod_cap)
        sc_vals = _PAGE_STEP_SCALAR_CACHE.get(sk)
        if sc_vals is None:
            sc_vals = (
                torch.tensor(page_tok_id, device=device, dtype=torch.int64),
                torch.zeros((), device=device, dtype=torch.int64),
                torch.ones((), device=device, dtype=torch.int64),
                torch.tensor(max(n_pg - 1, 0), device=device, dtype=torch.int64),
                torch.tensor(mod_cap - 1, device=device, dtype=torch.int64),
                torch.tensor(mod_pm, device=device, dtype=torch.int64),
                torch.tensor(mod_cap, device=device, dtype=torch.int64),
            )
            _PAGE_STEP_SCALAR_CACHE[sk] = sc_vals
        _, z_i64, _, _, mx_tok, pm_v, cap_v = sc_vals
        flat_idx = torch.remainder(next_page, pm_v) * cap_v + next_tok.clamp(z_i64, mx_tok)
        c_out = cos_flat.index_select(0, flat_idx).unsqueeze(0)
        s_out = sin_flat.index_select(0, flat_idx).unsqueeze(0)
        res = (c_out, s_out)
        pe_map[tbl_key] = res
        return res

    main_pe = _lookup(main_key, main_cos_flat, main_sin_flat, pm, cap_tok)

    idx_pe: tuple[torch.Tensor, torch.Tensor] | None = None
    if getattr(idx, "rope_mode", None) == "page2d" and getattr(idx, "rotary_emb_2d", None) is not None:
        if router.index_dim == idx.head_dim:
            idx_tbl = _get_rotary_2d_table(idx.rotary_emb_2d, device, dtype)
            if idx_tbl is None:
                return None
            idx_pe = _lookup(
                idx_tbl[0],
                idx_tbl[1],
                idx_tbl[2],
                int(idx.rotary_emb_2d.page_mod),
                idx_tbl[3],
            )
            return main_pe, idx_pe
    if getattr(idx, "rotary_emb_1d", None) is not None:
        return None
    return main_pe, main_pe


def _get_packed_linear_group(
    owner: Any,
    cache_attr: str,
    layers: tuple[Any, ...],
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    if not all(_is_plain_linear(layer) for layer in layers):
        return None
    w0 = layers[0].weight
    dev, dt = w0.device, w0.dtype
    has_bias = layers[0].bias is not None
    if any(
        layer.weight.device != dev
        or layer.weight.dtype != dt
        or (layer.bias is not None) != has_bias
        or (has_bias and (layer.bias.device != dev or layer.bias.dtype != dt))
        for layer in layers
    ):
        return None
    versions = tuple(
        (layer.weight._version, layer.bias._version if has_bias else -1)
        for layer in layers
    )
    cached = getattr(owner, cache_attr, None)
    if (
        cached is not None
        and cached[0] == versions
        and cached[1].device == dev
        and cached[1].dtype == dt
    ):
        return cached[1], cached[2]
    w_cat = torch.cat([layer.weight.detach() for layer in layers], dim=0).contiguous()
    b_cat = (
        torch.cat([layer.bias.detach() for layer in layers], dim=0).contiguous()
        if has_bias
        else None
    )
    setattr(owner, cache_attr, (versions, w_cat, b_cat))
    return w_cat, b_cat


def _append_chunked_dash_idx_k(
    past_kv: Any,
    layer_idx: int,
    idx_k_new: torch.Tensor,
) -> torch.Tensor:
    cur = past_kv._dash_idx_k[layer_idx]
    bufs: dict[int, list[Any]] | None = getattr(past_kv, "_ruda_idx_k_bufs", None)
    if bufs is None:
        bufs = {}
        past_kv._ruda_idx_k_bufs = bufs
    entry = bufs.get(layer_idx)
    prev_len = cur.shape[1]
    total = prev_len + idx_k_new.shape[1]
    dim = idx_k_new.shape[2]

    if (
        entry is None
        or cur.data_ptr() != entry[0].data_ptr()
        or prev_len != entry[1]
    ):
        cap = ((total + _KV_CHUNK_TOKENS - 1) // _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS
        buf = torch.empty((1, cap, dim), dtype=idx_k_new.dtype, device=idx_k_new.device)
        buf[:, :prev_len, :].copy_(cur)
        buf[:, prev_len:total, :].copy_(idx_k_new)
        view = buf[:, :total, :]
        past_kv._dash_idx_k[layer_idx] = view
        bufs[layer_idx] = [buf, total]
        return view

    buf = entry[0]
    if total > buf.shape[1]:
        new_cap = max(
            buf.shape[1] + _KV_CHUNK_TOKENS,
            ((total + _KV_CHUNK_TOKENS - 1) // _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS,
        )
        next_buf = torch.empty((1, new_cap, dim), dtype=buf.dtype, device=buf.device)
        next_buf[:, :prev_len, :].copy_(buf[:, :prev_len, :])
        buf = next_buf
    buf[:, prev_len:total, :].copy_(idx_k_new)
    view = buf[:, :total, :]
    past_kv._dash_idx_k[layer_idx] = view
    entry[0], entry[1] = buf, total
    return view


def _fast_block_scores_headcls_decode(
    router: Any,
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    q_pos: torch.Tensor,
    nblk: int,
    past_kv: Any,
    layer_idx: int,
) -> torch.Tensor:
    """Incremental ``head_cls`` block-summary cache for single-token causal decode.

    Since ``router.local_blocks >= 1``, causal decode queries (``q_pos < S``) attend
    remote candidate blocks ``c <= qblk - local_blocks < S // block_size``, all of
    which are already 100% complete ``block_size``-token chunks whose ``head_cls``
    summaries never change as new tokens are appended. We summarize each completed
    block once (1 block every ``block_size`` tokens) and score with one GEMV.
    """
    seq_len = idx_k.shape[1]
    dim = idx_k.shape[2]
    bs = int(router.block_size)
    inv_sqrt_d = 1.0 / math.sqrt(dim)
    device = idx_k.device

    kbar_map: dict[int, list[Any]] | None = getattr(past_kv, "_ruda_kbar_bufs", None)
    if kbar_map is None:
        kbar_map = {}
        past_kv._ruda_kbar_bufs = kbar_map

    n_complete = seq_len // bs
    entry = kbar_map.get(layer_idx)
    if entry is None or entry[1] * bs > seq_len:
        cap_blks = max(128, ((nblk + 64 + 63) // 64) * 64)
        kbar_buf = torch.zeros((1, cap_blks, dim), dtype=torch.float32, device=device)
        complete_done = 0
        entry = [kbar_buf, 0]
        kbar_map[layer_idx] = entry
    else:
        kbar_buf, complete_done = entry[0], entry[1]
        if nblk > kbar_buf.shape[1]:
            new_cap = max(kbar_buf.shape[1] + 128, ((nblk + 64 + 63) // 64) * 64)
            next_kb = torch.zeros((1, new_cap, dim), dtype=torch.float32, device=device)
            if complete_done > 0:
                next_kb[:, :complete_done, :].copy_(kbar_buf[:, :complete_done, :])
            kbar_buf = next_kb
            entry[0] = kbar_buf

    if complete_done < n_complete:
        hc_cached = getattr(router, "_ruda_hc_col_cache", None)
        hc_param = router.head_cls
        if (
            hc_cached is None
            or hc_cached[0] != hc_param._version
            or hc_cached[1].device != device
        ):
            hc_col = hc_param.detach().to(device=device, dtype=torch.float32).view(dim, 1)
            router._ruda_hc_col_cache = (hc_param._version, hc_col)
        else:
            hc_col = hc_cached[1]

        num_new = n_complete - complete_done
        kk_c = idx_k[0, complete_done * bs : n_complete * bs, :].view(num_new, bs, dim)
        aw = (torch.matmul(kk_c, hc_col).squeeze(-1) * inv_sqrt_d).clamp(
            -_DASH_ACT_CLAMP, _DASH_ACT_CLAMP
        )
        w = torch.softmax(aw, dim=-1)
        kb_new = torch.nan_to_num(
            torch.bmm(w.unsqueeze(1), kk_c).squeeze(1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        kbar_buf[0, complete_done:n_complete, :].copy_(kb_new)
        entry[1] = n_complete

    idx_consts = _BLOCK_SCORE_IDX_CACHE.get((device, nblk))
    if idx_consts is None:
        blk_cap = max(256, ((nblk + 127) // 128) * 128)
        base_consts = _BLOCK_SCORE_IDX_CACHE.get((device, blk_cap))
        if base_consts is None:
            blk_arange = torch.arange(blk_cap, device=device, dtype=torch.int64).view(
                1, 1, blk_cap
            )
            score_neg_t = torch.tensor(_DASH_SCORE_NEG, device=device, dtype=torch.float32)
            base_consts = (blk_arange, score_neg_t)
            _BLOCK_SCORE_IDX_CACHE[(device, blk_cap)] = base_consts
        idx_consts = (base_consts[0][:, :, :nblk], base_consts[1])
        _BLOCK_SCORE_IDX_CACHE[(device, nblk)] = idx_consts
    blk_ids, score_neg_t = idx_consts

    z = (torch.matmul(idx_q, kbar_buf[:, :nblk, :].transpose(-1, -2)) * inv_sqrt_d).clamp(
        -_DASH_ACT_CLAMP, _DASH_ACT_CLAMP
    )
    qp_i64 = q_pos if q_pos.dtype == torch.int64 else q_pos.to(torch.int64)
    max_rem_blk = (qp_i64 // bs) - int(router.local_blocks)
    keep = (blk_ids <= max_rem_blk[:, :, None]) & (blk_ids < n_complete)
    return torch.where(keep, z, score_neg_t)


def fast_dash_route_select(
    block_scores: torch.Tensor,
    block_cand: torch.Tensor | None,
    params: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``_infer_route_select`` + ``1.5-entmax`` without redundant sort/cumsum/D2H."""
    device = block_scores.device
    nblk = block_scores.shape[-1]
    topm = int(params["topm"])
    m_win = max(1, min(topm, nblk)) if topm > 0 else nblk
    k_sel = max(1, min(int(params["K"]), m_win))

    ckey = (device, m_win)
    consts = _ROUTE_SELECT_CONST_CACHE.get(ckey)
    if consts is None:
        rho_1d = torch.arange(1, m_win + 1, device=device, dtype=torch.float32)
        rho = rho_1d.view(1, 1, m_win)
        inv_rho = (1.0 / rho_1d).view(1, 1, m_win)
        inv_rho_2d = (1.0 / rho_1d).view(1, m_win)
        triu_ones = torch.triu(
            torch.ones((m_win, m_win), device=device, dtype=torch.float32)
        )
        entmax_neg_t = torch.tensor(_DASH_ENTMAX_NEG, device=device, dtype=torch.float32)
        half_neg_score = torch.tensor(
            _DASH_SCORE_NEG * 0.5, device=device, dtype=torch.float32
        )
        consts = (rho, inv_rho, inv_rho_2d, triu_ones, entmax_neg_t, half_neg_score)
        _ROUTE_SELECT_CONST_CACHE[ckey] = consts
    rho, inv_rho, inv_rho_2d, triu_ones, entmax_neg_t, half_neg_score = consts

    remote = block_scores > half_neg_score
    if block_cand is not None:
        cand = remote & block_cand
        cand = torch.where(cand.any(dim=-1, keepdim=True), cand, remote)
    else:
        cand = remote

    x = torch.where(cand, block_scores * float(params["idx_scale"]), entmax_neg_t)
    xv, xi = x.topk(m_win, dim=-1)  # descending

    # Exact 1.5-entmax over the already-sorted top-M window [1, 1, M].
    xh = (xv - xv[..., :1]) * 0.5
    if xh.shape[0] == 1 and xh.shape[1] == 1:
        pair = torch.cat((xh[0], (xh * xh)[0]), dim=0)  # [2, M]
        means = torch.matmul(pair, triu_ones) * inv_rho_2d
        mean = means[0:1].unsqueeze(0)
        mean_sq = means[1:2].unsqueeze(0)
    else:
        flat_x = xh.reshape(-1, m_win)
        pair = torch.cat((flat_x, flat_x * flat_x), dim=0)
        means = torch.matmul(pair, triu_ones) * inv_rho_2d
        n_rows = flat_x.shape[0]
        mean = means[:n_rows].view_as(xh)
        mean_sq = means[n_rows:].view_as(xh)

    ss = rho * (mean_sq - mean * mean)
    delta = ((1.0 - ss) * inv_rho).clamp_min(0.0)
    tau = mean - torch.sqrt(delta)
    support_idx = (tau <= xh).sum(dim=-1, keepdim=True).clamp_min(1) - 1
    tau_star = tau.gather(-1, support_idx)
    prior_m = (xh - tau_star).clamp_min(0.0)
    prior_m = prior_m * prior_m

    topi = xi[..., :k_sel]
    prior = prior_m[..., :k_sel]
    valid = cand.gather(-1, topi)

    logp = torch.log(prior.clamp_min(float(params["floor"])))
    valid_f = valid.float()
    cnt = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu = (logp * valid_f).sum(dim=-1, keepdim=True) / cnt
    bias = ((logp - mu) * (1.0 / float(params["sigma"]))) * valid_f
    return topi, bias, valid


def _get_padded_allow_cand(attn: Any, allow: torch.Tensor, nblk: int) -> torch.Tensor:
    cached = getattr(attn, "_ruda_allow_cand_cache", None)
    allow_len = allow.shape[-1]
    if (
        cached is not None
        and cached[0] == allow.data_ptr()
        and cached[1] == allow_len
        and cached[2].shape[-1] >= nblk
    ):
        return cached[2][:, :, :nblk]
    cap = max(256, ((nblk + 128 + 127) // 128) * 128)
    buf = torch.zeros((allow.shape[0], 1, cap), dtype=torch.bool, device=allow.device)
    copy_len = min(allow_len, cap)
    buf[:, 0, :copy_len].copy_(allow[:, :copy_len])
    attn._ruda_allow_cand_cache = (allow.data_ptr(), allow_len, buf)
    return buf[:, :, :nblk]


def _with_llama_rotary(fn: FunctionType) -> FunctionType | None:
    llama_fn = fn.__globals__.get("_llama_apply_rotary_pos_emb")
    if not callable(llama_fn) or getattr(llama_fn, "_ruda_llama_rope_patched", False):
        return None

    def _fast_llama_rope(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not args and not kwargs:
            return _apply_fast_half_rope(q, k, cos, sin, llama_fn)
        return llama_fn(q, k, cos, sin, *args, **kwargs)

    _fast_llama_rope._ruda_llama_rope_patched = True  # type: ignore[attr-defined]
    ns = dict(fn.__globals__)
    ns["_llama_apply_rotary_pos_emb"] = _fast_llama_rope
    cloned = FunctionType(
        fn.__code__,
        ns,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    cloned.__kwdefaults__ = fn.__kwdefaults__
    cloned.__annotations__ = dict(fn.__annotations__)
    cloned.__dict__.update(fn.__dict__)
    cloned.__qualname__ = fn.__qualname__
    return cloned


def _patch_sparse_decode_in_globals(fn: Any) -> FunctionType | None:
    if not isinstance(fn, FunctionType):
        return None
    g = fn.__globals__
    orig_decode = g.get("_decode_attend")
    if not callable(orig_decode) or getattr(orig_decode, "_ruda_sparse_gather_patched", False):
        return None

    def _fast_decode_attend(
        q: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        topi: torch.Tensor,
        bias: torch.Tensor,
        valid: torch.Tensor,
        q_pos: torch.Tensor,
        block_size: int,
        local_window: int,
        scale: float,
    ) -> torch.Tensor:
        if q.device.type != "ruda" and not getattr(_fast_decode_attend, "_allow_cpu_test", False):
            return orig_decode(
                q, k_all, v_all, topi, bias, valid, q_pos, block_size, local_window, scale
            )
        return sparse_kv_gather_decode_attend(
            q,
            k_all,
            v_all,
            topi,
            bias,
            valid,
            q_pos,
            block_size,
            local_window,
            scale,
            fallback_fn=orig_decode,
        )

    _fast_decode_attend._ruda_sparse_gather_patched = True  # type: ignore[attr-defined]
    _fast_decode_attend._ruda_orig_decode_attend = orig_decode  # type: ignore[attr-defined]

    namespace = dict(g)
    namespace["_decode_attend"] = _fast_decode_attend
    orig_llama_rope = g.get("_llama_apply_rotary_pos_emb")
    if callable(orig_llama_rope) and not getattr(
        orig_llama_rope, "_ruda_llama_rope_patched", False
    ):

        def _fast_llama_rope(
            q: torch.Tensor,
            k: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not args and not kwargs:
                return _apply_fast_half_rope(q, k, cos, sin, orig_llama_rope)
            return orig_llama_rope(q, k, cos, sin, *args, **kwargs)

        _fast_llama_rope._ruda_llama_rope_patched = True  # type: ignore[attr-defined]
        namespace["_llama_apply_rotary_pos_emb"] = _fast_llama_rope

    fallback_dash = FunctionType(
        fn.__code__,
        namespace,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    fallback_dash.__kwdefaults__ = fn.__kwdefaults__
    fallback_dash.__annotations__ = dict(fn.__annotations__)
    fallback_dash.__dict__.update(fn.__dict__)
    fallback_dash.__qualname__ = fn.__qualname__

    # If `fn` matches the Unlimited-OCR-2 / DASH `_dash_decode_forward(self, hidden_states, position_ids, past_kv)`
    # contract, install the fused low-launch single-token decode fast path on top of `fallback_dash`.
    orig_router_qk = g.get("_router_qk")
    orig_block_scores = g.get("_block_scores_infer")
    orig_indexer_rope = g.get("_dash_indexer_rope")
    if (
        fn.__name__ == "_dash_decode_forward"
        and callable(orig_llama_rope)
        and callable(orig_router_qk)
        and callable(orig_block_scores)
        and callable(orig_indexer_rope)
    ):

        def _fused_dash_decode_forward(
            self: Any,
            hidden_states: torch.Tensor,
            position_ids: torch.Tensor | None,
            past_kv: Any,
        ) -> Any:
            if (
                hidden_states.device.type != "ruda"
                or torch.is_grad_enabled()
                or hidden_states.ndim != 3
                or hidden_states.shape[0] != 1
                or hidden_states.shape[1] != 1
                or past_kv is None
                or not hasattr(past_kv, "_dash_idx_k")
                or self.layer_idx not in past_kv._dash_idx_k
                or getattr(self, "dash_router", None) is None
                or not hasattr(self.dash_router, "_infer_params")
            ):
                return fallback_dash(self, hidden_states, position_ids, past_kv)

            with _trusted_decode_index_scope():
                return _fused_dash_decode_body(self, hidden_states, position_ids, past_kv)

        def _fused_dash_decode_body(
            self: Any,
            hidden_states: torch.Tensor,
            position_ids: torch.Tensor | None,
            past_kv: Any,
        ) -> Any:

            idx = self.indexer
            router = self.dash_router
            nh = self.config.num_attention_heads
            nkv = self.config.num_key_value_heads
            hd = self.head_dim
            device = hidden_states.device

            if position_ids is None:
                past = past_kv.get_seq_length(self.layer_idx)
                position_ids = torch.arange(
                    past, past + 1, device=device, dtype=torch.int64
                ).unsqueeze(0)

            packed_qkv = _get_packed_linear_group(
                self, "_ruda_qkv_pack", (self.q_proj, self.k_proj, self.v_proj)
            )
            if packed_qkv is not None:
                qkv = F.linear(hidden_states, packed_qkv[0], packed_qkv[1])
                q_dim = nh * hd
                kv_dim = nkv * hd
                q = qkv[..., :q_dim].view(1, 1, nh, hd).transpose(1, 2)
                k = qkv[..., q_dim : q_dim + kv_dim].view(1, 1, nkv, hd).transpose(1, 2)
                v = qkv[..., q_dim + kv_dim :].view(1, 1, nkv, hd).transpose(1, 2)
            else:
                q = self.q_proj(hidden_states).view(1, 1, nh, hd).transpose(1, 2)
                k = self.k_proj(hidden_states).view(1, 1, nkv, hd).transpose(1, 2)
                v = self.v_proj(hidden_states).view(1, 1, nkv, hd).transpose(1, 2)

            fast_ropes = _fast_page2d_step_rope(
                self, idx, router, v.dtype, device, past_kv
            )
            if fast_ropes is not None:
                (cos, sin), idx_pe = fast_ropes
            else:
                coords = None
                if (
                    getattr(self, "main_rope_mode", None) == "page2d"
                    and getattr(self, "rotary_emb_2d_main", None) is not None
                ):
                    coords = self._main_rope_coords(1, past_kv)
                if coords is not None:
                    cos, sin = self.rotary_emb_2d_main(v, coords[0], coords[1])
                else:
                    cos, sin = self.rotary_emb(v, position_ids)
                idx_pe = orig_indexer_rope(
                    self,
                    idx,
                    router,
                    v,
                    position_ids,
                    coords if getattr(idx, "rope_mode", None) == "page2d" else None,
                    (cos, sin),
                )

            q, k = _apply_fast_half_rope(q, k, cos, sin, orig_llama_rope)
            k_all, v_all = past_kv.update(k, v, self.layer_idx)

            p = router._infer_params
            d = int(router.index_dim)
            with torch.autocast(device_type=device.type, enabled=False):
                packed_rqk = _get_packed_linear_group(
                    router, "_ruda_rqk_pack", (router.q_proj, router.k_proj)
                )
                if packed_rqk is not None:
                    rqk = F.linear(hidden_states, packed_rqk[0], packed_rqk[1])
                    iq_raw, ik_raw = rqk.split(d, dim=-1)
                    idx_q = router.q_norm(iq_raw).view(1, 1, 1, d)
                    idx_k_new = router.k_norm(ik_raw).view(1, 1, 1, d)
                    if idx_pe is not None:
                        ic, isin = idx_pe
                        if ic.shape[-1] != d:
                            ic, isin = ic[..., :d], isin[..., :d]
                        idx_q, idx_k_new = _apply_fast_half_rope(
                            idx_q, idx_k_new, ic, isin, orig_llama_rope
                        )
                    iqk_f32 = torch.cat((idx_q[:, 0], idx_k_new[:, 0]), dim=1).float()
                    iqk_f32 = torch.nan_to_num(
                        iqk_f32, nan=0.0, posinf=0.0, neginf=0.0
                    )
                    idx_q_f32 = iqk_f32[:, 0:1, :]
                    idx_k_f32 = iqk_f32[:, 1:2, :]
                else:
                    idx_q_f32, idx_k_f32 = orig_router_qk(router, hidden_states, idx_pe)

                idx_k = _append_chunked_dash_idx_k(past_kv, self.layer_idx, idx_k_f32)
                seq_len = k_all.shape[2]
                nblk = (seq_len + router.block_size - 1) // router.block_size

                if (
                    getattr(router, "stage0", "") == "head_cls"
                    and int(getattr(router, "local_blocks", 0)) >= 1
                ):
                    sc = _fast_block_scores_headcls_decode(
                        router,
                        idx_q_f32,
                        idx_k,
                        position_ids,
                        nblk,
                        past_kv,
                        self.layer_idx,
                    )
                else:
                    sc = orig_block_scores(router, idx_q_f32, idx_k, position_ids, nblk)

                allow = getattr(self, "_dash_dec_allow", None)
                cand = (
                    _get_padded_allow_cand(self, allow, nblk)
                    if allow is not None and router.image_only
                    else None
                )
                topi, bias, valid = fast_dash_route_select(sc, cand, p)
                out = sparse_kv_gather_decode_attend(
                    q,
                    k_all,
                    v_all,
                    topi,
                    bias,
                    valid,
                    position_ids,
                    router.block_size,
                    router.local_window,
                    router._scale,
                    fallback_fn=orig_decode,
                )

            out = out.to(hidden_states.dtype).transpose(1, 2).contiguous().reshape(1, 1, -1)
            return self.o_proj(out), None, past_kv, None

        _fused_dash_decode_forward._ruda_orig_dash_decode = fn  # type: ignore[attr-defined]
        return _fused_dash_decode_forward

    return fallback_dash


def _make_fp32_layernorm_forward():
    def _ln_forward(module: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
        if (
            x.device.type != "ruda"
            or torch.is_grad_enabled()
            or x.dtype not in (torch.float16, torch.bfloat16)
            or (module.weight is not None and module.weight.dtype != x.dtype)
            or (module.bias is not None and module.bias.dtype != x.dtype)
        ):
            return module._ruda_opt_original_forward(x)
        return F.layer_norm(
            x, module.normalized_shape, module.weight, module.bias, module.eps
        )

    return _ln_forward


_dash_moe_native_ready = False
_dash_moe_native_lock = RLock()


def _initialize_dash_moe_native() -> Any:
    global _dash_moe_native_ready
    try:
        from . import _C, _native
    except Exception:
        return None
    with _dash_moe_native_lock:
        if not _dash_moe_native_ready:
            ver = getattr(_native, "ruda_torch_dash_moe_api_version", None)
            fn = getattr(_native, "ruda_torch_dash_moe_graph", None)
            if (
                ver is None
                or fn is None
                or not hasattr(_C, "initialize_dash_moe_graph")
                or not hasattr(_C, "NativeDashMoeGraph")
            ):
                return None
            ver.restype = ctypes.c_uint32
            if ver() != 1 or getattr(_C, "dash_moe_graph_api_version", 0) != 1:
                return None
            _C.initialize_dash_moe_graph(ctypes.cast(fn, ctypes.c_void_p).value)
            _dash_moe_native_ready = True
    return _C


def _choose_graph_batch_bucket(requested_batch: int) -> int:
    for bucket in (1, 2, 4, 8, 16):
        if requested_batch <= bucket:
            return bucket
    raise ValueError(f"NativeDashMoeGraph supports batch <= 16, got {requested_batch}")


def _choose_graph_capacity_bucket(batch_bucket: int, min_capacity: int) -> int | None:
    tiers = (
        (2048, 4096, 8192, 16384)
        if batch_bucket == 1
        else (1280, 1536, 2048, 3072, 4096)
        if batch_bucket >= 8
        else (2048, 4096, 8192)
    )
    for cap in tiers:
        if min_capacity <= cap:
            return cap
    return None


class DashMoeDecodeEngine:
    """Thin Python owner around ``_C.NativeDashMoeGraph``."""

    def __init__(self, native_graph: Any, batch: int, capacity: int, num_layers: int) -> None:
        self.graph = native_graph
        self.batch = batch
        self.capacity = capacity
        self.num_layers = num_layers

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
            self.graph = None

    def load_prefill_slot(
        self,
        slot: int,
        prefill_len: int,
        cache: Any,
        *,
        src_batch_idx: int = 0,
    ) -> None:
        tensors: list[torch.Tensor] = []
        for l in range(self.num_layers):
            k_l = cache.key_cache[l][src_batch_idx : src_batch_idx + 1, :, :prefill_len, :]
            v_l = cache.value_cache[l][src_batch_idx : src_batch_idx + 1, :, :prefill_len, :]
            if k_l.stride(-1) != 1 or k_l.stride(-2) != k_l.shape[-1]:
                k_l = k_l.contiguous()
            if v_l.stride(-1) != 1 or v_l.stride(-2) != v_l.shape[-1]:
                v_l = v_l.contiguous()
            idx_l = cache._dash_idx_k[l][
                src_batch_idx : src_batch_idx + 1, :prefill_len, :
            ].contiguous()
            tensors.extend((k_l, v_l, idx_l))
        self.graph.load_prefill_slot(int(slot), int(prefill_len), tensors)

    def generate_batch(
        self,
        *,
        slot_metas: list[tuple[int, ...]],
        pf_cnt_rows: list[list[int]],
        bmin_bmax_rows: list[list[int]],
        max_new_tokens: int,
        max_length: int,
        page_token_id: int,
        eos_token_id: int,
        max_page_tokens: int,
        ngram_size: int,
        ngram_window: int,
        whitelist_ids: set[int] | list[int],
    ) -> tuple[list[list[int]], list[str], int]:
        assert len(slot_metas) == self.batch
        assert len(pf_cnt_rows) == self.batch
        assert len(bmin_bmax_rows) == self.batch

        max_pages_in = max(1, max((len(r) for r in pf_cnt_rows), default=1))
        max_nblk_in = max(1, max((len(r) // 2 for r in bmin_bmax_rows), default=1))
        wl_sorted = sorted(int(x) for x in whitelist_ids if int(x) >= 0)

        active_prefills = [m[1] for m in slot_metas if m[8] != 0]
        min_pf = min(active_prefills) if active_prefills else 1
        eff_max_new = max(1, min(int(max_new_tokens), self.capacity - min_pf + 1))

        u64_params = [
            int(eff_max_new),
            int(max_length),
            int(page_token_id) & 0xFFFFFFFFFFFFFFFF,
            int(eos_token_id) & 0xFFFFFFFFFFFFFFFF,
            max(0, int(max_page_tokens)),
            max(0, int(ngram_size)),
            max(0, int(ngram_window)),
            int(max_pages_in),
            int(max_nblk_in),
            len(wl_sorted),
        ]

        i32_buf: list[int] = []
        for meta in slot_metas:
            assert len(meta) == 10
            i32_buf.extend(int(v) for v in meta)
        for row in pf_cnt_rows:
            padded = list(row[:max_pages_in]) + [0] * max(0, max_pages_in - len(row))
            i32_buf.extend(int(v) for v in padded)
        target_bm_len = max_nblk_in * 2
        for row in bmin_bmax_rows:
            padded = list(row[:target_bm_len]) + [-1] * max(0, target_bm_len - len(row))
            i32_buf.extend(int(v) for v in padded)
        i32_buf.extend(wl_sorted)

        tok_lists, fin_codes, replays = self.graph.generate(u64_params, i32_buf)
        reasons = ["stop" if int(code) == 1 else "length" for code in fin_codes]
        return [[int(t) for t in seq] for seq in tok_lists], reasons, int(replays)


def _get_or_build_dash_moe_engine(
    causal_lm: nn.Module,
    *,
    batch_bucket: int,
    min_capacity: int,
    dash_topm: int,
) -> DashMoeDecodeEngine | None:
    c_ext = _initialize_dash_moe_native()
    if c_ext is None:
        return None
    cap_bucket = _choose_graph_capacity_bucket(batch_bucket, min_capacity)
    if cap_bucket is None:
        return None

    decoder = getattr(causal_lm, "model", None)
    lm_head = getattr(causal_lm, "lm_head", None)
    if decoder is None or not _is_plain_bias_free_linear(lm_head):
        return None
    embed = getattr(decoder, "embed_tokens", None)
    final_norm = getattr(decoder, "norm", None)
    layers = list(getattr(decoder, "layers", ()))
    if (
        type(embed) is not nn.Embedding
        or final_norm is None
        or not isinstance(getattr(final_norm, "weight", None), torch.Tensor)
        or not (1 <= len(layers) <= 64)
    ):
        return None

    device = lm_head.weight.device
    dtype = lm_head.weight.dtype
    if device.type != "ruda" or dtype not in (torch.float16, torch.bfloat16):
        return None
    if embed.weight.device != device or embed.weight.dtype != dtype:
        return None
    if final_norm.weight.device != device or final_norm.weight.dtype != dtype:
        return None

    vocab_size, hidden_size = lm_head.weight.shape
    if tuple(embed.weight.shape) != (vocab_size, hidden_size):
        return None
    if tuple(final_norm.weight.shape) != (hidden_size,):
        return None

    try:
        from ._streams import current_stream

        stream_id = current_stream(device).stream_id
    except Exception:
        stream_id = 0

    engines: dict[Any, DashMoeDecodeEngine] | None = getattr(
        causal_lm, "_ruda_dash_moe_engines", None
    )
    if engines is None:
        engines = {}
        causal_lm._ruda_dash_moe_engines = engines

    cache_key = (device, dtype, stream_id, batch_bucket, cap_bucket, int(dash_topm))
    existing = engines.get(cache_key)
    if existing is not None and existing.graph is not None:
        return existing

    # Inspect architecture and pack any missing layer weights cleanly on device.
    attn0 = getattr(layers[0], "self_attn", None)
    idx0 = getattr(attn0, "indexer", None) if attn0 is not None else None
    rot_main = getattr(attn0, "rotary_emb_2d_main", None) if attn0 is not None else None
    rot_idx = getattr(idx0, "rotary_emb_2d", None) if idx0 is not None else None
    router0 = getattr(attn0, "dash_router", None) if attn0 is not None else None
    if (
        attn0 is None
        or idx0 is None
        or router0 is None
        or rot_main is None
        or rot_idx is None
        or getattr(attn0, "main_rope_mode", None) != "page2d"
        or getattr(idx0, "rope_mode", None) != "page2d"
        or int(getattr(idx0, "rope_page_span", 0) or 0) != 0
    ):
        return None

    head_dim = int(attn0.head_dim)
    index_dim = int(router0.index_dim)
    num_heads = int(attn0.config.num_attention_heads)
    num_kv_heads = int(attn0.config.num_key_value_heads)
    block_size = int(router0.block_size)
    local_blocks = int(router0.local_blocks)
    n_tok = int(rot_main.n_tok)
    page_mod = int(rot_main.page_mod)
    page_token_id = int(idx0.page_token_id)

    if (
        head_dim != int(rot_main.dim)
        or index_dim != head_dim
        or int(rot_idx.dim) != head_dim
        or int(rot_idx.n_tok) != n_tok
        or int(rot_idx.page_mod) != page_mod
        or block_size != 32
        or head_dim % 32 != 0
        or not (32 <= head_dim <= 256)
        or index_dim > 128
    ):
        return None

    inv_tok_f32 = rot_main.inv_tok.detach().to(device=device, dtype=torch.float32).contiguous()
    inv_page_f32 = rot_main.inv_page.detach().to(device=device, dtype=torch.float32).contiguous()
    idx_inv_tok = rot_idx.inv_tok.detach().to(device=device, dtype=torch.float32)
    idx_inv_page = rot_idx.inv_page.detach().to(device=device, dtype=torch.float32)
    if not torch.allclose(inv_tok_f32, idx_inv_tok) or not torch.allclose(
        inv_page_f32, idx_inv_page
    ):
        return None

    rms_eps = float(
        getattr(
            final_norm,
            "variance_epsilon",
            getattr(final_norm, "eps", getattr(causal_lm.config, "rms_norm_eps", 1e-6)),
        )
    )

    p0 = getattr(router0, "_infer_params", None)
    if not isinstance(p0, dict):
        return None
    topm = int(p0["topm"])
    k_budget = int(p0["K"])
    sigma = float(p0["sigma"])
    if not (1 <= topm <= 32) or not (1 <= k_budget <= 16) or sigma <= 0.0:
        return None
    inv_sigma = 1.0 / sigma

    bindings: list[torch.Tensor] = [
        embed.weight.detach().contiguous(),
        final_norm.weight.detach().contiguous(),
        lm_head.weight.detach().contiguous(),
        inv_tok_f32,
        inv_page_f32,
    ]

    dense_inter = 0
    moe_inter = 0
    shared_inter = 0
    num_experts = 0
    top_k = 0
    norm_topk_prob = False
    use_sigmoid = False
    routed_scaling = 1.0
    layer_moe_mask = 0
    idx_scales: list[float] = []
    floors: list[float] = []

    with torch.no_grad():
        for l_idx, layer in enumerate(layers):
            in_norm = getattr(layer, "input_layernorm", None)
            post_norm = getattr(layer, "post_attention_layernorm", None)
            attn = getattr(layer, "self_attn", None)
            router = getattr(attn, "dash_router", None) if attn is not None else None
            if in_norm is None or post_norm is None or attn is None or router is None:
                return None
            if (
                getattr(router, "stage0", "") != "head_cls"
                or int(router.block_size) != block_size
                or int(router.local_blocks) != local_blocks
                or int(router.index_dim) != index_dim
            ):
                return None
            p_l = getattr(router, "_infer_params", None)
            if (
                not isinstance(p_l, dict)
                or int(p_l["K"]) != k_budget
                or int(p_l["topm"]) != topm
                or abs(float(p_l["sigma"]) - sigma) > 1e-6
            ):
                return None
            idx_scales.append(float(p_l["idx_scale"]))
            floors.append(float(p_l["floor"]))

            projs = (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                router.q_proj,
                router.k_proj,
            )
            if not all(_is_plain_bias_free_linear(p) for p in projs) or not _is_plain_bias_free_linear(
                attn.o_proj
            ):
                return None
            packed_qkv_rqk = _get_packed_linear_group(
                attn, "_ruda_dash_qkv_rqk_pack", projs
            )
            if packed_qkv_rqk is None or packed_qkv_rqk[1] is not None:
                return None

            rq_w = getattr(router.q_norm, "_ruda_graph_w", None)
            if rq_w is None or rq_w[0] != router.q_norm.weight._version or rq_w[1].device != device:
                rq_t = router.q_norm.weight.detach().to(device=device, dtype=dtype).contiguous()
                router.q_norm._ruda_graph_w = (router.q_norm.weight._version, rq_t)
            else:
                rq_t = rq_w[1]

            rk_w = getattr(router.k_norm, "_ruda_graph_w", None)
            if rk_w is None or rk_w[0] != router.k_norm.weight._version or rk_w[1].device != device:
                rk_t = router.k_norm.weight.detach().to(device=device, dtype=dtype).contiguous()
                router.k_norm._ruda_graph_w = (router.k_norm.weight._version, rk_t)
            else:
                rk_t = rk_w[1]

            hc_w = getattr(router, "_ruda_graph_hc_f32", None)
            if hc_w is None or hc_w[0] != router.head_cls._version or hc_w[1].device != device:
                hc_t = router.head_cls.detach().to(device=device, dtype=torch.float32).contiguous()
                router._ruda_graph_hc_f32 = (router.head_cls._version, hc_t)
            else:
                hc_t = hc_w[1]

            bindings.extend(
                (
                    in_norm.weight.detach().contiguous(),
                    post_norm.weight.detach().contiguous(),
                    packed_qkv_rqk[0],
                    attn.o_proj.weight.detach().contiguous(),
                    rq_t,
                    rk_t,
                    hc_t,
                )
            )

            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                return None
            moe_det = _detect_modulelist_moe(mlp)
            if moe_det is not None:
                experts, trio = moe_det
                gate = getattr(mlp, "gate", None)
                if gate is None or not isinstance(getattr(gate, "weight", None), torch.Tensor):
                    return None
                scoring = str(getattr(gate, "scoring_func", "softmax"))
                topk_method = str(getattr(gate, "topk_method", "greedy"))
                if topk_method != "greedy" or scoring not in ("softmax", "sigmoid"):
                    return None
                gu_bank, dn_bank = _ensure_packed_moe_banks(mlp, trio, rebind_views=True)
                cur_e, _, cur_mi = dn_bank.shape
                cur_tk = int(getattr(gate, "top_k", getattr(mlp, "num_experts_per_tok", 0)))
                cur_norm = bool(getattr(gate, "norm_topk_prob", False))
                cur_sig = scoring == "sigmoid"
                cur_scale = float(getattr(gate, "routed_scaling_factor", 1.0))

                if num_experts == 0:
                    num_experts = cur_e
                    moe_inter = cur_mi
                    top_k = cur_tk
                    norm_topk_prob = cur_norm
                    use_sigmoid = cur_sig
                    routed_scaling = cur_scale
                elif (
                    cur_e != num_experts
                    or cur_mi != moe_inter
                    or cur_tk != top_k
                    or cur_norm != norm_topk_prob
                    or cur_sig != use_sigmoid
                    or abs(cur_scale - routed_scaling) > 1e-6
                ):
                    return None

                gw_cached = getattr(gate, "_ruda_graph_w_f32", None)
                if (
                    gw_cached is None
                    or gw_cached[0] != gate.weight._version
                    or gw_cached[1].device != device
                ):
                    gw_f32 = gate.weight.detach().to(device=device, dtype=torch.float32).contiguous()
                    gate._ruda_graph_w_f32 = (gate.weight._version, gw_f32)
                else:
                    gw_f32 = gw_cached[1]

                bindings.extend((gw_f32, gu_bank.detach(), dn_bank.detach()))

                shared = getattr(mlp, "shared_experts", None)
                if shared is not None:
                    strio = _detect_mlp_trio(shared)
                    if strio is None or not all(
                        _is_plain_bias_free_linear(getattr(shared, n)) for n in strio
                    ):
                        return None
                    sh_gu = _get_packed_linear_group(
                        shared,
                        "_ruda_graph_gu_pack",
                        (getattr(shared, strio[0]), getattr(shared, strio[1])),
                    )
                    if sh_gu is None or sh_gu[1] is not None:
                        return None
                    sh_dn = getattr(shared, strio[2]).weight.detach().contiguous()
                    cur_si = sh_dn.shape[1]
                    if shared_inter == 0:
                        shared_inter = cur_si
                    elif shared_inter != cur_si:
                        return None
                    bindings.extend((sh_gu[0], sh_dn))
                elif shared_inter != 0:
                    return None

                layer_moe_mask |= 1 << l_idx
            else:
                dtrio = _detect_mlp_trio(mlp)
                if dtrio is None or not all(
                    _is_plain_bias_free_linear(getattr(mlp, n)) for n in dtrio
                ):
                    return None
                d_gu = _get_packed_linear_group(
                    mlp,
                    "_ruda_graph_gu_pack",
                    (getattr(mlp, dtrio[0]), getattr(mlp, dtrio[1])),
                )
                if d_gu is None or d_gu[1] is not None:
                    return None
                d_dn = getattr(mlp, dtrio[2]).weight.detach().contiguous()
                cur_di = d_dn.shape[1]
                if dense_inter == 0:
                    dense_inter = cur_di
                elif dense_inter != cur_di:
                    return None
                bindings.extend((d_gu[0], d_dn))

    # Release stale engines before allocating a new one to keep peak VRAM low on 15 GB GPUs.
    if batch_bucket >= 8:
        stale_keys = [k for k in engines if k != cache_key]
    elif batch_bucket > 1:
        stale_keys = [k for k in engines if k[3] > 1 and k != cache_key]
    else:
        stale_keys = [k for k in engines if k[3] == 1 and k != cache_key]
    for sk in stale_keys:
        engines.pop(sk).close()
    if stale_keys:
        _ruda_sync_or_empty(empty=True)

    int_cfg = [
        batch_bucket,
        len(layers),
        hidden_size,
        dense_inter,
        moe_inter,
        shared_inter,
        num_heads,
        num_kv_heads,
        head_dim,
        index_dim,
        vocab_size,
        cap_bucket,
        block_size,
        local_blocks,
        topm,
        k_budget,
        n_tok,
        page_mod & 0xFFFFFFFFFFFFFFFF,
        page_token_id & 0xFFFFFFFFFFFFFFFF,
        num_experts,
        top_k,
        int(norm_topk_prob),
        int(use_sigmoid),
        layer_moe_mask,
    ]
    float_cfg = [rms_eps, routed_scaling, inv_sigma, *idx_scales, *floors]
    native_graph = c_ext.NativeDashMoeGraph(bindings, int_cfg, float_cfg)
    engine = DashMoeDecodeEngine(native_graph, batch_bucket, cap_bucket, len(layers))
    engines[cache_key] = engine
    return engine


def _extract_slot_prefill_meta(
    causal_lm: nn.Module,
    cache: Any,
    *,
    batch_idx: int,
    first_tok: int,
    prefill_len: int,
    active: bool,
    expected_pages: int,
) -> tuple[tuple[int, ...], list[int], list[int]] | None:
    st_map = getattr(cache, "_page_rope_state", None)
    upg = getattr(cache, "_uocr_pg", None)
    idx_map = getattr(cache, "_dash_idx_k", None)
    if (
        not isinstance(st_map, dict)
        or 0 not in st_map
        or not isinstance(upg, dict)
        or not isinstance(idx_map, dict)
    ):
        return None
    st0 = st_map[0]
    rope_tok = int(st0["tok"][batch_idx].item())
    rope_page = int(st0["page"][batch_idx].item())
    n_pg = int(st0["n_pg"])
    pf_cnt_row = st0["pf_cnt"][batch_idx].to("cpu", dtype=torch.int32).tolist()
    mcum = int(upg["mcum"][batch_idx].item())
    pp = int(upg["pp"][batch_idx].item())

    router0 = causal_lm.model.layers[0].self_attn.dash_router
    if getattr(router0, "image_only", True):
        bmin_1d = upg["bmin"][batch_idx].to("cpu", dtype=torch.int32)
        bmax_1d = upg["bmax"][batch_idx].to("cpu", dtype=torch.int32)
        pf_nblk = int(bmin_1d.numel())
        bm_row = torch.stack((bmin_1d, bmax_1d), dim=-1).reshape(-1).tolist()
    else:
        pf_nblk = 1
        bm_row = [-1, -1]

    meta = (
        int(first_tok),
        int(prefill_len),
        rope_tok,
        rope_page,
        mcum,
        pp,
        n_pg,
        pf_nblk,
        1 if active else 0,
        int(expected_pages),
    )
    return meta, pf_cnt_row, bm_row


def _resolve_uocr_module_globals(causal_lm: nn.Module, method: Any) -> dict[str, Any] | None:
    import sys as _sys

    if callable(method):
        raw_fn = inspect.unwrap(getattr(method, "__func__", method))
        g = getattr(raw_fn, "__globals__", None)
        if isinstance(g, dict) and "configure_dash_inference" in g:
            return g
    mod_obj = _sys.modules.get(type(causal_lm).__module__)
    g2 = vars(mod_obj) if mod_obj is not None else None
    if isinstance(g2, dict) and "configure_dash_inference" in g2:
        return g2
    return None


def _ruda_sync_or_empty(empty: bool = False) -> None:
    pkg = globals().get("__package__")
    import sys as _sys

    ruda_pkg = _sys.modules.get(pkg) if pkg else None
    if ruda_pkg is None:
        return
    fn = getattr(ruda_pkg, "empty_cache" if empty else "synchronize", None)
    if callable(fn):
        fn()


def _install_vision_projector_drain_hook(causal_lm: nn.Module) -> None:
    decoder = getattr(causal_lm, "model", None)
    proj = getattr(decoder, "projector", None) if decoder is not None else None
    if proj is None or hasattr(proj, "_ruda_orig_proj_forward"):
        return
    proj._ruda_orig_proj_forward = proj.forward

    def _draining_proj_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        out = self._ruda_orig_proj_forward(x)
        if isinstance(out, torch.Tensor) and out.device.type == "ruda" and not torch.is_grad_enabled():
            # Drain multi-GB temporary SAM/CLIP addmm scratch pages before the next vision tile/LLM prefill.
            _ruda_sync_or_empty(empty=True)
        return out

    proj.forward = MethodType(_draining_proj_forward, proj)


def _install_uocr_native_generate_hook(causal_lm: nn.Module) -> bool:
    orig_gen = getattr(causal_lm, "_uocr_generate", None)
    if not callable(orig_gen) or hasattr(causal_lm, "_ruda_orig_uocr_generate"):
        return False
    g = _resolve_uocr_module_globals(causal_lm, orig_gen)
    if g is None:
        return False
    configure_dash_inference = g.get("configure_dash_inference")
    no_repeat_ngram_fn = g.get("_uocr_no_repeat_ngram")
    page_count_guard_fn = g.get("_uocr_page_count_guard")
    text_streamer_cls = g.get("TextStreamer")
    if not (
        callable(configure_dash_inference)
        and callable(no_repeat_ngram_fn)
        and callable(page_count_guard_fn)
    ):
        return False

    causal_lm._ruda_orig_uocr_generate = orig_gen

    @torch.no_grad()
    def _fast_uocr_generate(
        self: Any,
        tokenizer: Any,
        input_ids: torch.Tensor,
        imgs: Any,
        seq_mask: Any,
        spatial: Any,
        max_new_tokens: int = 16384,
        max_length: int = 131072,
        temperature: float = 0.0,
        page_count_guard: bool = True,
        max_page_tokens: int = 20000,
        ngram_size: int = 0,
        ngram_window: int = 100,
        ngram_whitelist: Any = None,
        dash_topm: int = 16,
        stream: bool = False,
        tps_interval: int = 0,
    ) -> dict[str, Any]:
        device = self.lm_head.weight.device
        if (
            device.type != "ruda"
            or self.training
            or torch.is_grad_enabled()
            or (temperature and temperature > 0)
            or int(input_ids.numel()) + 2 > 16384
        ):
            return self._ruda_orig_uocr_generate(
                tokenizer,
                input_ids,
                imgs,
                seq_mask,
                spatial,
                max_new_tokens=max_new_tokens,
                max_length=max_length,
                temperature=temperature,
                page_count_guard=page_count_guard,
                max_page_tokens=max_page_tokens,
                ngram_size=ngram_size,
                ngram_window=ngram_window,
                ngram_whitelist=ngram_whitelist,
                dash_topm=dash_topm,
                stream=stream,
                tps_interval=tps_interval,
            )

        from transformers.cache_utils import DynamicCache

        ids = input_ids.unsqueeze(0).to(device)
        prompt_ids = input_ids.tolist()
        sp_cfg = getattr(self.config, "sparse_attention_config", None)
        page_id = (
            int((sp_cfg or {}).get("page_token_id", 128827))
            if isinstance(sp_cfg, dict)
            else 128827
        )
        eos_id = int(tokenizer.eos_token_id)
        expected_pages = prompt_ids.count(page_id) if page_count_guard else 0
        guard_st = {"marker_cum": 0, "scanned": 0, "page_len": 0}
        wl_set = set(ngram_whitelist or [])

        kw: dict[str, Any] = {}
        if imgs is not None:
            kw = dict(
                images=[(imgs[0].to(device), imgs[1].to(device), spatial)],
                images_seq_mask=seq_mask.unsqueeze(0).to(device),
                images_spatial_crop=spatial,
            )

        cfg = self.config
        saved_cfg = (getattr(cfg, "_ring_window", None), getattr(cfg, "sliding_window", None))
        cfg._ring_window = None
        cfg.sliding_window = None
        dash_state = configure_dash_inference(self.model, True, topm=dash_topm)
        streamer = (
            text_streamer_cls(tokenizer, skip_prompt=False, skip_special_tokens=False)
            if (stream and callable(text_streamer_cls))
            else None
        )
        gen: list[int] = []
        finish = "length"
        t0 = time.time()
        t_first = None
        try:
            cache = DynamicCache()
            s_len = int(ids.shape[1])
            out = self.model(
                input_ids=ids,
                past_key_values=cache,
                use_cache=True,
                position_ids=torch.arange(s_len, device=device)[None],
                return_dict=True,
                **kw,
            )
            cache = out.past_key_values
            h = out.last_hidden_state[:, -1:]

            if max_new_tokens > 0:
                logits0 = self.lm_head(h).float()[0, -1]
                if ngram_size > 0:
                    logits0 = no_repeat_ngram_fn(logits0, gen, ngram_size, ngram_window, wl_set)
                if expected_pages > 0:
                    logits0 = page_count_guard_fn(
                        logits0,
                        gen,
                        expected_pages,
                        page_id,
                        eos_id,
                        max_page_tokens,
                        guard_st,
                    )
                nxt0 = int(torch.argmax(logits0))
                t_first = time.time()
                if nxt0 == eos_id:
                    finish = "stop"
                else:
                    gen.append(nxt0)
                    if max_new_tokens > 1 and s_len + 1 < max_length:
                        min_cap = s_len + min(int(max_new_tokens), 4096) + 8
                        engine = _get_or_build_dash_moe_engine(
                            self,
                            batch_bucket=1,
                            min_capacity=min_cap,
                            dash_topm=dash_topm,
                        )
                        extracted = (
                            _extract_slot_prefill_meta(
                                self,
                                cache,
                                batch_idx=0,
                                first_tok=nxt0,
                                prefill_len=s_len,
                                active=True,
                                expected_pages=expected_pages,
                            )
                            if engine is not None
                            else None
                        )
                        if engine is not None and extracted is not None:
                            meta0, pf_row0, bm_row0 = extracted
                            engine.load_prefill_slot(0, s_len, cache, src_batch_idx=0)
                            del out, cache, h, logits0
                            tok_lists, reasons, _ = engine.generate_batch(
                                slot_metas=[meta0],
                                pf_cnt_rows=[pf_row0],
                                bmin_bmax_rows=[bm_row0],
                                max_new_tokens=int(max_new_tokens),
                                max_length=int(max_length),
                                page_token_id=page_id,
                                eos_token_id=eos_id,
                                max_page_tokens=int(max_page_tokens),
                                ngram_size=int(ngram_size),
                                ngram_window=int(ngram_window),
                                whitelist_ids=wl_set,
                            )
                            gen = tok_lists[0]
                            finish = reasons[0]
                        else:
                            # Graceful eager fallback if custom hooks/layers disabled CudaGraph.
                            for _ in range(1, max_new_tokens):
                                pos = s_len + len(gen) - 1
                                if pos + 1 >= max_length:
                                    break
                                out = self.model(
                                    input_ids=torch.tensor([[gen[-1]]], device=device),
                                    past_key_values=cache,
                                    use_cache=True,
                                    position_ids=torch.tensor([[pos]], device=device),
                                    return_dict=True,
                                )
                                cache = out.past_key_values
                                h = out.last_hidden_state
                                logits = self.lm_head(h).float()[0, -1]
                                if ngram_size > 0:
                                    logits = no_repeat_ngram_fn(
                                        logits, gen, ngram_size, ngram_window, wl_set
                                    )
                                if expected_pages > 0:
                                    logits = page_count_guard_fn(
                                        logits,
                                        gen,
                                        expected_pages,
                                        page_id,
                                        eos_id,
                                        max_page_tokens,
                                        guard_st,
                                    )
                                nxt = int(torch.argmax(logits))
                                if nxt == eos_id:
                                    finish = "stop"
                                    break
                                gen.append(nxt)

            if streamer is not None and gen:
                streamer.put(torch.tensor(gen, dtype=torch.long))
            if tps_interval and gen and t_first is not None:
                dt = time.time() - t_first
                print(
                    f"\n[TPS] tokens={len(gen)} avg={len(gen) / max(dt, 1e-6):.1f} t/s",
                    flush=True,
                )
        finally:
            configure_dash_inference(self.model, False, state=dash_state)
            cfg._ring_window, cfg.sliding_window = saved_cfg
            if streamer is not None:
                streamer.end()
            _ruda_sync_or_empty(empty=False)

        text = tokenizer.decode(gen, skip_special_tokens=False)
        return {
            "text": text,
            "token_ids": gen,
            "prompt_token_ids": prompt_ids,
            "finish_reason": finish,
            "num_pages_out": gen.count(page_id),
            "expected_pages": expected_pages,
            "time": time.time() - t0,
            "prefill_time": (t_first - t0) if t_first else None,
        }

    causal_lm._uocr_generate = MethodType(_fast_uocr_generate, causal_lm)
    return True


def _encode_uocr_global_vision_batch(
    decoder: nn.Module,
    ori_batch: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    vis_batch_size: int = 1,
) -> torch.Tensor:
    """SAM-ViT + CLIP-L + Linear projector over ``[B, 3, H, W]`` global page views.

    Defaults to ``vis_batch_size=1`` because 1024x1024 SAM-ViT global attention
    materializes a ``[mb, 12, 4096, 4096]`` relative-position bias (~0.8 GB FP32 at
    ``mb=1``, which already saturates all SMs across ``12 * 4096 = 49,152`` query rows).
    """
    sam_model = decoder.sam_model
    vision_model = decoder.vision_model
    projector = decoder.projector
    newline = decoder.image_newline
    sep = decoder.view_seperator
    total_b = ori_batch.shape[0]
    step = max(1, int(vis_batch_size))
    chunks: list[torch.Tensor] = []

    for start in range(0, total_b, step):
        sub = ori_batch[start : start + step].to(device=device, dtype=dtype)
        mb = sub.shape[0]
        f1 = sam_model(sub)
        f2 = vision_model(sub, f1)
        merged = torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1)
        proj = projector(merged)
        _, hw, n_dim = proj.shape
        side = int(hw**0.5)
        grid = proj.view(mb, side, side, n_dim)
        nl = newline.view(1, 1, 1, n_dim).expand(mb, side, 1, n_dim)
        with_nl = torch.cat((grid, nl), dim=2).reshape(mb, -1, n_dim)
        sp = sep.view(1, 1, n_dim).expand(mb, 1, n_dim)
        chunks.append(torch.cat((with_nl, sp), dim=1))
        del sub, f1, f2, merged, proj
        _ruda_sync_or_empty(empty=True)
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def infer_unlimited_ocr_batch(
    model: nn.Module,
    tokenizer: Any,
    image_files: list[Any],
    *,
    prompt: str = "",
    output_path: str = "",
    base_size: int = 1024,
    image_size: int = 1024,
    crop_mode: bool | None = False,
    save_results: bool = False,
    max_length: int = 131072,
    max_new_tokens: int = 1536,
    batch_size: int = 16,
    vis_batch_size: int = 1,
    no_repeat_ngram_size: int = 0,
    ngram_window: int = 100,
    ngram_whitelist_token_ids: Any = None,
    page_count_guard: bool = True,
    max_page_tokens: int = 20000,
    dash_topm: int = 16,
    max_crops: int = 16,
    return_dict: bool = False,
) -> list[Any]:
    """High-throughput batched multi-page OCR using batched Vision/Prefill + ``NativeDashMoeGraph``.

    Processes ``image_files`` as independent single-page OCR streams in parallel batches of up
    to ``batch_size`` (`1..=16`), sharing expert & dense weight reads across all ``B`` pages
    inside a single ``CudaGraph`` launch per token step.
    """
    if not image_files:
        return []
    batch_size = max(1, min(16, int(batch_size)))
    device = model.lm_head.weight.device
    param_dtype = model.lm_head.weight.dtype

    orig_gen = getattr(model, "_ruda_orig_uocr_generate", getattr(model, "_uocr_generate", None))
    g = _resolve_uocr_module_globals(model, orig_gen)
    if device.type != "ruda" or g is None or "_uocr_build_inputs" not in g:
        # Fallback to sequential `model.infer` on CPU / native PyTorch CUDA reference.
        out_seq = []
        for idx, img in enumerate(image_files):
            sub_out = os.path.join(output_path, f"page_{idx:04d}") if output_path else ""
            res = model.infer(
                tokenizer,
                prompt=prompt,
                image_file=img,
                output_path=sub_out,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                save_results=save_results,
                eval_mode=True,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=no_repeat_ngram_size,
                ngram_window=ngram_window,
                ngram_whitelist_token_ids=ngram_whitelist_token_ids,
                temperature=0.0,
                page_count_guard=page_count_guard,
                max_page_tokens=max_page_tokens,
                dash_topm=dash_topm,
                max_crops=max_crops,
                return_dict=return_dict,
            )
            out_seq.append(res)
        return out_seq

    build_inputs_fn = g["_uocr_build_inputs"]
    configure_dash_inference = g["configure_dash_inference"]
    pil_image_cls = g["Image"]
    from transformers.cache_utils import DynamicCache

    base_prompt = prompt or "Multi page parsing."
    n_ph = base_prompt.count("<image>")
    if n_ph == 0:
        page_prompt = "<PAGE><image>" + base_prompt
    elif n_ph == 1:
        page_prompt = base_prompt
    else:
        raise ValueError(f"infer_unlimited_ocr_batch expects 0 or 1 <image> in prompt, got {n_ph}")

    sp_cfg = getattr(model.config, "sparse_attention_config", None)
    page_id = (
        int((sp_cfg or {}).get("page_token_id", 128827))
        if isinstance(sp_cfg, dict)
        else 128827
    )
    eos_id = int(tokenizer.eos_token_id)
    wl_set = set(ngram_whitelist_token_ids or [])
    eff_ngram_win = int(ngram_window) if ngram_window and ngram_window > 0 else 100

    all_results: list[Any] = []
    cfg = model.config
    saved_cfg = (getattr(cfg, "_ring_window", None), getattr(cfg, "sliding_window", None))
    cfg._ring_window = None
    cfg.sliding_window = None
    dash_state = configure_dash_inference(model.model, True, topm=dash_topm)

    try:
        for chunk_start in range(0, len(image_files), batch_size):
            chunk_files = image_files[chunk_start : chunk_start + batch_size]
            cur_b = len(chunk_files)
            bucket_b = _choose_graph_batch_bucket(cur_b)
            t_chunk0 = time.time()

            pil_imgs = [
                f.convert("RGB")
                if isinstance(f, pil_image_cls.Image)
                else pil_image_cls.open(f).convert("RGB")
                for f in chunk_files
            ]
            built = [
                build_inputs_fn(
                    tokenizer,
                    page_prompt,
                    [im],
                    crop_mode=crop_mode,
                    base_size=base_size,
                    image_size=image_size,
                    max_crops=max_crops,
                )
                for im in pil_imgs
            ]

            s_lens = [int(item[0].numel()) for item in built]
            max_s = max(s_lens)
            min_cap = max_s + min(int(max_new_tokens), 1600 if bucket_b >= 8 else 4096) + 8
            engine = _get_or_build_dash_moe_engine(
                model,
                batch_bucket=bucket_b,
                min_capacity=min_cap,
                dash_topm=dash_topm,
            )
            if engine is None:
                # Fallback if capacity exceeded
                for idx_local, img in enumerate(chunk_files):
                    sub_out = (
                        os.path.join(output_path, f"page_{chunk_start + idx_local:04d}")
                        if output_path
                        else ""
                    )
                    all_results.append(
                        model.infer(
                            tokenizer,
                            prompt=page_prompt,
                            image_file=img,
                            output_path=sub_out,
                            base_size=base_size,
                            image_size=image_size,
                            crop_mode=crop_mode,
                            save_results=save_results,
                            eval_mode=True,
                            max_length=max_length,
                            max_new_tokens=max_new_tokens,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                            ngram_window=eff_ngram_win,
                            ngram_whitelist_token_ids=ngram_whitelist_token_ids,
                            temperature=0.0,
                            page_count_guard=page_count_guard,
                            max_page_tokens=max_page_tokens,
                            dash_topm=dash_topm,
                            max_crops=max_crops,
                            return_dict=return_dict,
                        )
                    )
                continue

            homogeneous_global = all(
                item[0].numel() == s_lens[0]
                and item[3] is not None
                and int(item[3][0, 0]) == 1
                and int(item[3][0, 1]) == 1
                for item in built
            )

            slot_metas: list[tuple[int, ...]] = []
            pf_cnt_rows: list[list[int]] = []
            bmin_bmax_rows: list[list[int]] = []
            prompt_id_lists = [item[0].tolist() for item in built]
            exp_pages_list = [
                pids.count(page_id) if page_count_guard else 0 for pids in prompt_id_lists
            ]

            if homogeneous_global:
                s_len = s_lens[0]
                ori_cpu = torch.cat([item[1][1] for item in built], dim=0)
                vis_feats = _encode_uocr_global_vision_batch(
                    model.model,
                    ori_cpu,
                    device=device,
                    dtype=param_dtype,
                    vis_batch_size=vis_batch_size,
                )
                del ori_cpu

                ids_batch = torch.stack([item[0] for item in built], dim=0).to(device)
                mask_batch = torch.stack([item[2] for item in built], dim=0).to(device)
                embeds_batch = model.model.get_input_embeddings()(ids_batch)
                embeds_batch.masked_scatter_(
                    mask_batch.unsqueeze(-1), vis_feats.reshape(-1, vis_feats.shape[-1])
                )
                del vis_feats, mask_batch

                cache = DynamicCache()
                pos_ids = (
                    torch.arange(s_len, device=device, dtype=torch.long)
                    .unsqueeze(0)
                    .expand(cur_b, -1)
                )
                out = model.model(
                    input_ids=ids_batch,
                    inputs_embeds=embeds_batch,
                    past_key_values=cache,
                    use_cache=True,
                    position_ids=pos_ids,
                    return_dict=True,
                )
                cache = out.past_key_values
                logits0 = model.lm_head(out.last_hidden_state[:, -1:]).float()[:, 0, :]
                for b_idx in range(cur_b):
                    if exp_pages_list[b_idx] > 0:
                        logits0[b_idx, eos_id] = float("-inf")
                nxt0_list = torch.argmax(logits0, dim=-1).to("cpu", dtype=torch.int32).tolist()
                t_prefill_done = time.time()

                st0 = cache._page_rope_state[0]
                upg = cache._uocr_pg
                tok_cpu = st0["tok"].to("cpu", dtype=torch.int32).tolist()
                page_cpu = st0["page"].to("cpu", dtype=torch.int32).tolist()
                n_pg = int(st0["n_pg"])
                pf_cnt_cpu = st0["pf_cnt"].to("cpu", dtype=torch.int32).tolist()
                mcum_cpu = upg["mcum"].to("cpu", dtype=torch.int32).tolist()
                pp_cpu = upg["pp"].to("cpu", dtype=torch.int32).tolist()
                image_only = bool(
                    getattr(model.model.layers[0].self_attn.dash_router, "image_only", True)
                )
                if image_only:
                    bmin_cpu = upg["bmin"].to("cpu", dtype=torch.int32)
                    bmax_cpu = upg["bmax"].to("cpu", dtype=torch.int32)
                    pf_nblk = int(bmin_cpu.shape[-1])
                    bm_all = (
                        torch.stack((bmin_cpu, bmax_cpu), dim=-1)
                        .reshape(cur_b, -1)
                        .tolist()
                    )
                else:
                    pf_nblk = 1
                    bm_all = [[-1, -1] for _ in range(cur_b)]

                for b_idx in range(cur_b):
                    nxt0 = int(nxt0_list[b_idx])
                    is_eos = nxt0 == eos_id
                    active = (not is_eos) and max_new_tokens > 1 and (s_len + 1 < max_length)
                    if active:
                        engine.load_prefill_slot(b_idx, s_len, cache, src_batch_idx=b_idx)
                    slot_metas.append(
                        (
                            -1 if is_eos else nxt0,
                            s_len,
                            int(tok_cpu[b_idx]),
                            int(page_cpu[b_idx]),
                            int(mcum_cpu[b_idx]),
                            int(pp_cpu[b_idx]),
                            n_pg,
                            pf_nblk,
                            1 if active else 0,
                            exp_pages_list[b_idx],
                        )
                    )
                    pf_cnt_rows.append(pf_cnt_cpu[b_idx])
                    bmin_bmax_rows.append(bm_all[b_idx])

                del out, cache, embeds_batch, ids_batch, logits0
                _ruda_sync_or_empty(empty=True)
            else:
                # Heterogeneous crop counts: prefill each item into its slot, then decode all in parallel.
                for b_idx, (inp_ids, imgs_b, mask_b, sp_b) in enumerate(built):
                    s_len = int(inp_ids.numel())
                    ids_1 = inp_ids.unsqueeze(0).to(device)
                    kw_b = dict(
                        images=[(imgs_b[0].to(device), imgs_b[1].to(device), sp_b)],
                        images_seq_mask=mask_b.unsqueeze(0).to(device),
                        images_spatial_crop=sp_b,
                    )
                    cache_b = DynamicCache()
                    out_b = model.model(
                        input_ids=ids_1,
                        past_key_values=cache_b,
                        use_cache=True,
                        position_ids=torch.arange(s_len, device=device)[None],
                        return_dict=True,
                        **kw_b,
                    )
                    cache_b = out_b.past_key_values
                    lg0 = model.lm_head(out_b.last_hidden_state[:, -1:]).float()[0, -1]
                    if exp_pages_list[b_idx] > 0:
                        lg0[eos_id] = float("-inf")
                    nxt0 = int(torch.argmax(lg0))
                    is_eos = nxt0 == eos_id
                    active = (not is_eos) and max_new_tokens > 1 and (s_len + 1 < max_length)
                    extracted = _extract_slot_prefill_meta(
                        model,
                        cache_b,
                        batch_idx=0,
                        first_tok=-1 if is_eos else nxt0,
                        prefill_len=s_len,
                        active=active,
                        expected_pages=exp_pages_list[b_idx],
                    )
                    assert extracted is not None
                    if active:
                        engine.load_prefill_slot(b_idx, s_len, cache_b, src_batch_idx=0)
                    slot_metas.append(extracted[0])
                    pf_cnt_rows.append(extracted[1])
                    bmin_bmax_rows.append(extracted[2])
                    del out_b, cache_b, lg0
                t_prefill_done = time.time()

            # Pad unused bucket slots (when cur_b < bucket_b) as inactive finished slots.
            for _ in range(cur_b, bucket_b):
                slot_metas.append((-1, 1, 0, 0, 0, 0, 1, 1, 0, 0))
                pf_cnt_rows.append([0])
                bmin_bmax_rows.append([-1, -1])

            tok_lists, reasons, replays = engine.generate_batch(
                slot_metas=slot_metas,
                pf_cnt_rows=pf_cnt_rows,
                bmin_bmax_rows=bmin_bmax_rows,
                max_new_tokens=int(max_new_tokens),
                max_length=int(max_length),
                page_token_id=page_id,
                eos_token_id=eos_id,
                max_page_tokens=int(max_page_tokens),
                ngram_size=int(no_repeat_ngram_size),
                ngram_window=eff_ngram_win,
                whitelist_ids=wl_set,
            )
            t_chunk_done = time.time()
            chunk_elapsed = t_chunk_done - t_chunk0
            prefill_elapsed = t_prefill_done - t_chunk0
            decode_elapsed = t_chunk_done - t_prefill_done

            for b_idx in range(cur_b):
                gen_b = tok_lists[b_idx]
                text_b = tokenizer.decode(gen_b, skip_special_tokens=False)
                if save_results and output_path:
                    sub_out = os.path.join(output_path, f"page_{chunk_start + b_idx:04d}")
                    model._uocr_save_results(text_b, [pil_imgs[b_idx]], sub_out)
                if return_dict:
                    all_results.append(
                        {
                            "text": text_b,
                            "token_ids": gen_b,
                            "prompt_token_ids": prompt_id_lists[b_idx],
                            "finish_reason": reasons[b_idx],
                            "num_pages_out": gen_b.count(page_id),
                            "expected_pages": exp_pages_list[b_idx],
                            "prompt": page_prompt,
                            "batch_size": cur_b,
                            "batch_time": chunk_elapsed,
                            "batch_prefill_time": prefill_elapsed,
                            "batch_decode_time": decode_elapsed,
                            "batch_replays": replays,
                            "time": chunk_elapsed / cur_b,
                            "prefill_time": prefill_elapsed / cur_b,
                        }
                    )
                else:
                    all_results.append(text_b)
    finally:
        configure_dash_inference(model.model, False, state=dash_state)
        cfg._ring_window, cfg.sliding_window = saved_cfg

    return all_results


def _install_chunked_dynamic_cache() -> bool:
    """Upgrade ``transformers.cache_utils.DynamicCache.update`` with chunked buffers on ``ruda``.

    During ``no_grad`` autoregressive decoding on ``ruda``, ``DynamicCache.update``
    otherwise executes ``torch.cat`` across the full sequence on every layer and token.
    This wrapper reserves capacity in ``_KV_CHUNK_TOKENS`` increments and writes new
    tokens in place, falling back immediately if external code replaces/truncates
    ``key_cache`` or ``value_cache``.
    """
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        return False

    if getattr(DynamicCache.update, "_ruda_chunked_kv_patched", False):
        return True

    orig_update = DynamicCache.update

    def _chunked_update(
        self: Any,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            key_states.device.type != "ruda"
            or torch.is_grad_enabled()
            or key_states.ndim != 4
            or value_states.ndim != 4
            or not hasattr(self, "key_cache")
            or not hasattr(self, "value_cache")
        ):
            return orig_update(self, key_states, value_states, layer_idx, cache_kwargs)

        new_tokens = key_states.shape[-2]
        if new_tokens == 0:
            return orig_update(self, key_states, value_states, layer_idx, cache_kwargs)

        buffers: dict[int, list[Any]] = getattr(self, "_ruda_kv_buffers", None)
        if buffers is None:
            buffers = {}
            self._ruda_kv_buffers = buffers

        # Track total seen tokens identically to DynamicCache when layer 0 updates.
        if layer_idx == 0 and hasattr(self, "_seen_tokens"):
            self._seen_tokens += new_tokens

        while len(self.key_cache) <= layer_idx:
            self.key_cache.append([])
            self.value_cache.append([])

        cur_k = self.key_cache[layer_idx]
        cur_v = self.value_cache[layer_idx]
        entry = buffers.get(layer_idx)

        if not isinstance(cur_k, torch.Tensor) or cur_k.numel() == 0:
            cap = ((new_tokens + _KV_CHUNK_TOKENS - 1) // _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS
            k_buf = torch.empty(
                (*key_states.shape[:-2], cap, key_states.shape[-1]),
                dtype=key_states.dtype,
                device=key_states.device,
            )
            v_buf = torch.empty(
                (*value_states.shape[:-2], cap, value_states.shape[-1]),
                dtype=value_states.dtype,
                device=value_states.device,
            )
            k_buf[..., :new_tokens, :].copy_(key_states)
            v_buf[..., :new_tokens, :].copy_(value_states)
            k_view = k_buf[..., :new_tokens, :]
            v_view = v_buf[..., :new_tokens, :]
            self.key_cache[layer_idx] = k_view
            self.value_cache[layer_idx] = v_view
            buffers[layer_idx] = [k_buf, v_buf, new_tokens]
            return k_view, v_view

        # Verify external code has not swapped or truncated the cached views.
        if (
            entry is None
            or cur_k.data_ptr() != entry[0].data_ptr()
            or cur_v.data_ptr() != entry[1].data_ptr()
            or cur_k.shape[-2] != entry[2]
        ):
            prev_len = cur_k.shape[-2]
            total = prev_len + new_tokens
            cap = ((total + _KV_CHUNK_TOKENS - 1) // _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS
            k_buf = torch.empty(
                (*key_states.shape[:-2], cap, key_states.shape[-1]),
                dtype=key_states.dtype,
                device=key_states.device,
            )
            v_buf = torch.empty(
                (*value_states.shape[:-2], cap, value_states.shape[-1]),
                dtype=value_states.dtype,
                device=value_states.device,
            )
            k_buf[..., :prev_len, :].copy_(cur_k)
            v_buf[..., :prev_len, :].copy_(cur_v)
            k_buf[..., prev_len:total, :].copy_(key_states)
            v_buf[..., prev_len:total, :].copy_(value_states)
            k_view = k_buf[..., :total, :]
            v_view = v_buf[..., :total, :]
            self.key_cache[layer_idx] = k_view
            self.value_cache[layer_idx] = v_view
            buffers[layer_idx] = [k_buf, v_buf, total]
            return k_view, v_view

        k_buf, v_buf, prev_len = entry
        total = prev_len + new_tokens
        if total > k_buf.shape[-2]:
            new_cap = max(
                k_buf.shape[-2] + _KV_CHUNK_TOKENS,
                ((total + _KV_CHUNK_TOKENS - 1) // _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS,
            )
            next_k = torch.empty(
                (*k_buf.shape[:-2], new_cap, k_buf.shape[-1]),
                dtype=k_buf.dtype,
                device=k_buf.device,
            )
            next_v = torch.empty(
                (*v_buf.shape[:-2], new_cap, v_buf.shape[-1]),
                dtype=v_buf.dtype,
                device=v_buf.device,
            )
            next_k[..., :prev_len, :].copy_(k_buf[..., :prev_len, :])
            next_v[..., :prev_len, :].copy_(v_buf[..., :prev_len, :])
            k_buf, v_buf = next_k, next_v

        k_buf[..., prev_len:total, :].copy_(key_states)
        v_buf[..., prev_len:total, :].copy_(value_states)
        k_view = k_buf[..., :total, :]
        v_view = v_buf[..., :total, :]
        self.key_cache[layer_idx] = k_view
        self.value_cache[layer_idx] = v_view
        entry[0], entry[1], entry[2] = k_buf, v_buf, total
        return k_view, v_view

    _chunked_update._ruda_chunked_kv_patched = True  # type: ignore[attr-defined]
    _chunked_update._ruda_orig_update = orig_update  # type: ignore[attr-defined]
    DynamicCache.update = _chunked_update
    return True


def optimize_transformers_inference(
    model: nn.Module,
    *,
    fuse_moe: bool = True,
    rebind_moe_views: bool = True,
    fuse_norm: bool = True,
    fuse_mlp: bool = True,
    pack_mlp_weights: bool = True,
    pack_qkv_weights: bool = True,
    fast_sdpa: bool = True,
    bypass_causal_mask: bool = True,
    fuse_rotary: bool = True,
    fuse_sparse_decode: bool = True,
    chunk_kv_cache: bool = True,
    trusted_indexing: bool = True,
    return_report: bool = False,
) -> nn.Module | tuple[nn.Module, OptimizationReport]:
    """Apply RUDA inference optimizations across standard HF and ``trust_remote_code`` modules.

    Parameters
    ----------
    model:
        Loaded ``torch.nn.Module`` (may be called before or after ``.to("ruda:0")`` / ``.cuda()``;
        calling after moving to ``ruda:0`` packs MoE expert banks directly on device).
    fuse_moe:
        Pack ``ModuleList`` SwiGLU experts into contiguous ``grouped_gemm`` banks and
        enable stacked 3D MoE ``grouped_gemm``, removing per-layer ``.cpu()`` syncs.
    rebind_moe_views:
        Rebind individual expert ``Parameter.data`` tensors as views into the packed
        MoE bank so zero extra VRAM is consumed while preserving ``state_dict()``.
    fuse_norm:
        Fuse standard ``*RMSNorm`` and Gemma-style ``(1 + weight)`` ``*RMSNorm`` modules.
    fuse_mlp:
        Fuse dense and shared-expert SwiGLU MLPs via ``ruda_torch.silu_mul``.
    fuse_rotary:
        Connect compatible ``apply_rotary_pos_emb`` calls to ``ruda_torch.apply_rotary_pos_emb``.
    fuse_sparse_decode:
        Replace $O(S)$ FP32 full-cache ``_decode_attend`` in DASH / ``Unlimited-OCR-2``
        attention layers with $O(1)$ sparse KV gather and incremental DASH routing.
    chunk_kv_cache:
        Enable pre-allocated chunked ``DynamicCache.update`` on ``ruda`` tensors during
        ``no_grad`` decoding to avoid per-token ``torch.cat`` reallocations.
    trusted_indexing:
        When ``True``, sets ``RUDA_TORCH_INDEX_CHECK=trusted`` (if unset) so ``F.embedding``,
        ``index_select``, and ``gather`` stay asynchronous on ``ruda`` without synchronous
        device-to-host status readbacks on every layer.
    return_report:
        When ``True``, returns ``(model, OptimizationReport)`` instead of ``model``.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    global _TRUSTED_DECODE_INDEXING
    _TRUSTED_DECODE_INDEXING = bool(trusted_indexing)

    if trusted_indexing:
        for emb in model.modules():
            if (
                type(emb) is nn.Embedding
                and getattr(emb.forward, "__func__", None) is nn.Embedding.forward
                and not _has_hooks(emb)
                and not hasattr(emb, "_ruda_opt_original_emb_forward")
            ):
                emb._ruda_opt_original_emb_forward = emb.forward

                def _emb_forward(mod: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
                    if (
                        input_ids.device.type == "ruda"
                        and not torch.is_grad_enabled()
                        and input_ids.numel() == 1
                    ):
                        with _trusted_decode_index_scope():
                            return mod._ruda_opt_original_emb_forward(input_ids)
                    return mod._ruda_opt_original_emb_forward(input_ids)

                emb.forward = MethodType(_emb_forward, emb)

    report = OptimizationReport()

    if fuse_moe:
        from .transformers_training import enable_transformers_moe

        before_stacked = sum(
            hasattr(m, "_ruda_original_forward") for m in model.modules()
        )
        enable_transformers_moe(model)
        report.stacked_moe_blocks = (
            sum(hasattr(m, "_ruda_original_forward") for m in model.modules())
            - before_stacked
        )

    from .transformers_fused import _with_rotary

    rotary_cache: dict[Any, Any] = {}
    sparse_decode_cache: dict[Any, Any] = {}
    moe_expert_children: set[int] = set()

    if fuse_moe:
        for module in model.modules():
            if hasattr(module, "_ruda_opt_original_moe_infer"):
                continue
            detected = _detect_modulelist_moe(module)
            if detected is None:
                continue
            experts, trio = detected
            for expert in experts:
                moe_expert_children.add(id(expert))
            module._ruda_opt_original_moe_infer = module.moe_infer
            module.moe_infer = MethodType(
                _make_moe_infer(trio, rebind_views=rebind_moe_views), module
            )
            first_w = getattr(experts[0], trio[0]).weight
            if first_w.device.type != "meta":
                _ensure_packed_moe_banks(module, trio, rebind_views=rebind_moe_views)
            report.moe_blocks += 1
        if report.moe_blocks > 0 and rebind_moe_views:
            pkg = globals().get("__package__")
            import sys as _sys

            ruda_pkg = _sys.modules.get(pkg) if pkg else None
            empty_fn = getattr(ruda_pkg, "empty_cache", None)
            if callable(empty_fn):
                empty_fn()

    for module in model.modules():
        if id(module) in moe_expert_children:
            continue
        cls = type(module)
        if _has_hooks(module):
            continue

        # 1. Sparse decode gather optimization (Unlimited-OCR-2 / DASH layers)
        if fuse_sparse_decode and hasattr(module, "_dash_decode_forward"):
            dash_fn = getattr(cls, "_dash_decode_forward", None)
            inst_fn = getattr(module._dash_decode_forward, "__func__", None)
            if callable(dash_fn) and inst_fn is dash_fn and not hasattr(
                module, "_ruda_opt_original_dash_decode"
            ):
                if dash_fn not in sparse_decode_cache:
                    patched_sd = _patch_sparse_decode_in_globals(dash_fn)
                    if patched_sd is not None and fuse_rotary:
                        rot_sd = _with_rotary(patched_sd)
                        if rot_sd is not None:
                            patched_sd = rot_sd
                    sparse_decode_cache[dash_fn] = patched_sd
                patched_dash = sparse_decode_cache[dash_fn]
                if patched_dash is not None:
                    module._ruda_opt_original_dash_decode = module._dash_decode_forward
                    module._dash_decode_forward = MethodType(patched_dash, module)
                    report.sparse_decode_modules += 1

        if hasattr(module, "_ruda_opt_original_forward") or hasattr(
            module, "_ruda_fused_original_forward"
        ):
            continue
        if getattr(module.forward, "__func__", None) is not cls.forward:
            continue

        # 2. RMSNorm (standard & Gemma 1+weight) & LayerNormfp32
        if fuse_norm:
            if isinstance(module, nn.LayerNorm) and cls.__name__ == "LayerNormfp32":
                module._ruda_opt_original_forward = module.forward
                module.forward = MethodType(_make_fp32_layernorm_forward(), module)
                report.fp32_layernorms += 1
                continue
            norm_info = _classify_rmsnorm(module)
            if norm_info is not None:
                kind, eps = norm_info
                module._ruda_opt_original_forward = module.forward
                if kind == "gemma":
                    module.forward = MethodType(_make_gemma_rms_forward(eps), module)
                    report.gemma_rms_norms += 1
                else:
                    module.forward = MethodType(_make_standard_rms_forward(eps), module)
                    report.rms_norms += 1
                continue

        # 3. Dense & shared-expert SwiGLU MLPs
        if fuse_mlp:
            trio = _detect_mlp_trio(module)
            if trio is not None:
                if pack_mlp_weights and _pack_dense_swiglu_mlp(
                    module, trio, rebind_views=rebind_moe_views
                ):
                    report.packed_swiglu_mlps += 1
                module._ruda_opt_original_forward = module.forward
                module.forward = MethodType(_make_swiglu_mlp_forward(trio), module)
                report.swiglu_mlps += 1
                continue

        # 3b. Dense Q+K+V projection packing with zero-extra-VRAM view rebinding
        if pack_qkv_weights and "Attention" in cls.__name__:
            if _pack_dense_qkv_attention(module, rebind_views=rebind_moe_views):
                report.packed_qkv_attentions += 1

        # 4. Attention sparse-decode & rotary embedding fusion
        orig_fwd = cls.forward
        if isinstance(orig_fwd, FunctionType):
            patched_fwd = None
            has_global_dash = False
            if fuse_sparse_decode and not hasattr(module, "_dash_decode_forward"):
                global_dash = orig_fwd.__globals__.get("_dash_decode_forward")
                if callable(global_dash):
                    if global_dash not in sparse_decode_cache:
                        sparse_decode_cache[global_dash] = _patch_sparse_decode_in_globals(
                            global_dash
                        )
                    patched_global_dash = sparse_decode_cache[global_dash]
                    if patched_global_dash is not None:
                        ns = dict(orig_fwd.__globals__)
                        ns["_dash_decode_forward"] = patched_global_dash
                        if fuse_rotary:
                            global_dash_prefill = ns.get("_dash_attn_forward")
                            if isinstance(global_dash_prefill, FunctionType):
                                rot_prefill = _with_llama_rotary(global_dash_prefill)
                                if rot_prefill is not None:
                                    ns["_dash_attn_forward"] = rot_prefill
                        patched_fwd = FunctionType(
                            orig_fwd.__code__,
                            ns,
                            orig_fwd.__name__,
                            orig_fwd.__defaults__,
                            orig_fwd.__closure__,
                        )
                        patched_fwd.__kwdefaults__ = orig_fwd.__kwdefaults__
                        patched_fwd.__annotations__ = dict(orig_fwd.__annotations__)
                        patched_fwd.__dict__.update(orig_fwd.__dict__)
                        patched_fwd.__qualname__ = orig_fwd.__qualname__
                        has_global_dash = True

            if fuse_rotary and "Attention" in cls.__name__:
                base_for_rotary = patched_fwd if patched_fwd is not None else orig_fwd
                cache_key = (orig_fwd, has_global_dash)
                if cache_key not in rotary_cache:
                    std_rot = _with_rotary(base_for_rotary)
                    llama_rot = _with_llama_rotary(
                        std_rot if std_rot is not None else base_for_rotary
                    )
                    rotary_cache[cache_key] = (
                        llama_rot if llama_rot is not None else std_rot
                    )
                rot_candidate = rotary_cache[cache_key]
                if rot_candidate is not None:
                    patched_fwd = rot_candidate
                    report.rotary_modules += 1

            if patched_fwd is not None:
                if has_global_dash:
                    report.sparse_decode_modules += 1
                module._ruda_opt_original_forward = module.forward
                module.forward = MethodType(patched_fwd, module)

    if fast_sdpa and not hasattr(model, "_uocr_generate"):
        sdpa_backend = _ensure_ruda_flash_sdpa_registered()
        if sdpa_backend is not None:
            seen_configs: set[int] = set()
            for mod in model.modules():
                cfg = getattr(mod, "config", None)
                if cfg is None:
                    continue
                cur_impl = getattr(cfg, "_attn_implementation", None)
                can_upgrade = cur_impl in (None, "sdpa", "flash_attention_2", _RUDA_FLASH_SDPA_NAME) or (
                    cur_impl == "eager" and not getattr(cfg, "output_attentions", False)
                )
                if can_upgrade:
                    if id(cfg) not in seen_configs:
                        seen_configs.add(id(cfg))
                        if cur_impl != _RUDA_FLASH_SDPA_NAME:
                            cfg._ruda_opt_original_attn_impl = cur_impl
                            cfg._attn_implementation = sdpa_backend
                    if "Attention" in type(mod).__name__:
                        report.fast_sdpa_modules += 1

    if bypass_causal_mask and not hasattr(model, "_uocr_generate"):
        for mod in model.modules():
            if _install_decoder_causal_mask_bypass(mod):
                report.causal_mask_bypass_models += 1

    if (
        (report.packed_swiglu_mlps > 0 or report.packed_qkv_attentions > 0)
        and rebind_moe_views
    ):
        pkg = globals().get("__package__")
        import sys as _sys

        ruda_pkg = _sys.modules.get(pkg) if pkg else None
        empty_fn = getattr(ruda_pkg, "empty_cache", None)
        if callable(empty_fn):
            empty_fn()

    if chunk_kv_cache:
        report.chunked_kv_cache = _install_chunked_dynamic_cache()

    from .packed_quantization import PackedLinear

    for mod in model.modules():
        if isinstance(mod, PackedLinear) and mod.strategy == "scalar" and getattr(mod, "_runtime_strategy", None) is None:
            mod._runtime_strategy = "auto"
            report.packed_linear_auto_tc += 1

    if fuse_sparse_decode and hasattr(model, "_uocr_generate"):
        _install_vision_projector_drain_hook(model)
        report.native_decode_graph_hook = _install_uocr_native_generate_hook(model)
        if not hasattr(model, "infer_batch"):
            model.infer_batch = MethodType(infer_unlimited_ocr_batch, model)
            report.batched_ocr_hook = True

    if return_report:
        return model, report
    return model


def warmup(
    model: nn.Module,
    *,
    seq_lengths: tuple[int, ...] | list[int] = (64, 512, 2048),
    batch_size: int = 1,
    device: torch.device | str | None = None,
    vocab_size: int | None = None,
    empty_cache_after: bool = True,
) -> dict[str, Any]:
    """Pre-compile and warm RUDA PTX/ruBLAS kernels for common inference sequence buckets.

    Compiled PTX kernels are automatically persisted to RUDA's disk PTX cache
    (``~/.cache/ruda`` or ``RUDA_PTX_CACHE_DIR`` unless ``RUDA_PTX_CACHE=0``), so
    subsequent processes skip IR-to-PTX compilation and load cached PTX directly.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    lengths = [int(s) for s in seq_lengths]
    if not lengths or any(s <= 0 for s in lengths):
        raise ValueError("seq_lengths must contain positive integers")

    if device is None:
        first_param = next(model.parameters(), None)
        if first_param is not None:
            dev = first_param.device
        else:
            first_buf = next(model.buffers(), None)
            dev = first_buf.device if first_buf is not None else torch.device("ruda:0")
    else:
        dev = torch.device(device)

    cfg = getattr(model, "config", None)
    if vocab_size is None:
        cfg_vocab = getattr(cfg, "vocab_size", None)
        vocab_limit = int(cfg_vocab) if isinstance(cfg_vocab, int) and cfg_vocab > 0 else 32
    else:
        vocab_limit = int(vocab_size)
    if vocab_limit <= 0:
        raise ValueError("vocab_size must be positive")

    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        accepts_mask = "attention_mask" in params or has_var_kw
        accepts_use_cache = "use_cache" in params or has_var_kw
        accepts_kw_ids = "input_ids" in params or has_var_kw
    except (TypeError, ValueError):
        accepts_mask = False
        accepts_use_cache = False
        accepts_kw_ids = False

    pkg = globals().get("__package__")
    import sys as _sys

    ruda_pkg = _sys.modules.get(pkg) if pkg else None
    sync_fn = getattr(ruda_pkg, "synchronize", None) if dev.type == "ruda" else None
    empty_fn = getattr(ruda_pkg, "empty_cache", None) if dev.type == "ruda" else None

    if callable(sync_fn):
        sync_fn(dev)
    t0 = time.perf_counter()
    per_bucket_ms: dict[int, float] = {}
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for seq_len in lengths:
                b0 = time.perf_counter()
                ids = torch.zeros((batch_size, seq_len), dtype=torch.long, device=dev)
                if vocab_limit > 1:
                    ids.copy_(
                        torch.arange(seq_len, device=dev, dtype=torch.long)
                        .remainder(min(vocab_limit, 256))
                        .unsqueeze(0)
                        .expand(batch_size, seq_len)
                    )
                call_kwargs: dict[str, Any] = {}
                if accepts_mask:
                    call_kwargs["attention_mask"] = torch.ones(
                        (batch_size, seq_len), dtype=torch.long, device=dev
                    )
                if accepts_use_cache:
                    call_kwargs["use_cache"] = False
                if accepts_kw_ids:
                    _ = model(input_ids=ids, **call_kwargs)
                else:
                    _ = model(ids)
                if callable(sync_fn):
                    sync_fn(dev)
                per_bucket_ms[seq_len] = round((time.perf_counter() - b0) * 1000.0, 3)
    finally:
        if was_training:
            model.train()
    if empty_cache_after and callable(empty_fn):
        empty_fn()
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "device": str(dev),
        "batch_size": batch_size,
        "seq_lengths": lengths,
        "bucket_ms": per_bucket_ms,
        "total_ms": total_ms,
    }
