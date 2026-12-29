"""Multi-GPU ``StaticGraph`` coordination and low-latency Tensor-Parallel Decode engine.

Eliminates per-layer host/Python collective synchronization during multi-GPU TP
inference by combining:
1. ``TpGraphCommunicator``: manages P2P (single-process ``cuCtxEnablePeerAccess``)
   or CUDA-IPC (multi-process ``CUipcMemHandle``) device buffers and produces the
   24-word ``int64`` GPU communicator descriptor consumed by
   ``GraphOp.tp_all_reduce`` (op 219) and ``GraphOp.tp_residual_all_reduce`` (op 220).
2. ``MultiDeviceStaticGraph``: coordinates ``W`` per-GPU ``StaticGraph`` instances
   across ``ruda:0..W-1`` and replays all ``W`` ``CUgraphExec`` handles concurrently
   on persistent native worker threads without holding the Python GIL.
3. ``TensorParallelDecodeGraph``: shards Transformer layer projections (MHA/GQA
   Attention + SwiGLU MLP + RMSNorm + RoPE + optional LM Head) across ``W`` GPUs
   and compiles all ``L`` layers—including every inter-GPU AllReduce + Residual—into
   a single ``StaticGraph`` per GPU.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import sys
from threading import RLock
from typing import Any

import torch

from ._graph_spec import GraphOp, TensorSpec, plan_layout
from .device_api import normalize_device_index, query_device_count


def _get_c_ext():
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, "_C", None) if pkg is not None else None


def _pack_perm(axes: Sequence[int]) -> float:
    return float(sum(int(axis) << (3 * idx) for idx, axis in enumerate(axes)))


class TpGraphCommunicator:
    """Owns P2P or CUDA-IPC staging/barrier buffers for in-graph TP AllReduce nodes."""

    def __init__(
        self,
        *,
        mode: str,
        world_size: int,
        devices: Sequence[int],
        handles: Sequence[int],
        comm_tensors: Sequence[torch.Tensor],
        max_elements: int,
        num_slots: int,
        p2p_direct: bool,
        rank: int | None = None,
    ):
        self.mode = mode
        self.world_size = int(world_size)
        self.devices = tuple(int(d) for d in devices)
        self._handles = list(handles)
        self._comm_tensors = tuple(comm_tensors)
        self.max_elements = int(max_elements)
        self.num_slots = int(num_slots)
        self.p2p_direct = bool(p2p_direct)
        self.rank = rank
        self._next_slot = 0
        self._closed = False
        self._lock = RLock()

    @classmethod
    def from_devices(
        cls,
        devices: Sequence[int | str | torch.device] | None = None,
        *,
        max_elements: int = 1048576,
        num_slots: int = 256,
        spin_limit: int = 50_000_000,
    ) -> "TpGraphCommunicator":
        c_ext = _get_c_ext()
        if c_ext is None or not hasattr(c_ext, "tp_create_in_process_channels"):
            raise RuntimeError("RUDA TP StaticGraph C++ extension is unavailable; rebuild native libraries")
        count = query_device_count(c_ext)
        if devices is None:
            ordinals = list(range(count))
        else:
            ordinals = [
                normalize_device_index(d, allow_none=False, count=count, c_ext=c_ext)
                for d in devices
            ]
        if not 1 <= len(ordinals) <= 8 or len(set(ordinals)) != len(ordinals):
            raise ValueError("TpGraphCommunicator requires 1..8 distinct RUDA devices")
        if type(max_elements) is not int or max_elements <= 0:
            raise ValueError("max_elements must be a positive integer")
        if type(num_slots) is not int or not 1 <= num_slots <= 32768:
            raise ValueError("num_slots must be an integer in 1..32768")
        if type(spin_limit) is not int or spin_limit < 0:
            raise ValueError("spin_limit must be a nonnegative integer")
        handles, comm_tensors, p2p_ok = c_ext.tp_create_in_process_channels(
            ordinals, max_elements, num_slots, spin_limit
        )
        return cls(
            mode="in_process",
            world_size=len(ordinals),
            devices=ordinals,
            handles=handles,
            comm_tensors=comm_tensors,
            max_elements=max_elements,
            num_slots=num_slots,
            p2p_direct=bool(p2p_ok),
        )

    @classmethod
    def from_process_group(
        cls,
        process_group: Any = None,
        *,
        device: int | str | torch.device | None = None,
        max_elements: int = 1048576,
        num_slots: int = 256,
        spin_limit: int = 50_000_000,
    ) -> "TpGraphCommunicator":
        import torch.distributed as dist
        from .distributed_training import gather_process_metadata

        c_ext = _get_c_ext()
        if c_ext is None or not hasattr(c_ext, "tp_create_ipc_channel"):
            raise RuntimeError("RUDA TP StaticGraph IPC extension is unavailable; rebuild native libraries")
        count = query_device_count(c_ext)
        dev_idx = normalize_device_index(device, allow_none=True, count=count, c_ext=c_ext)

        if hasattr(process_group, "rank") and hasattr(process_group, "world_size") and hasattr(
            process_group, "gather_metadata"
        ):
            rank = int(process_group.rank)
            world_size = int(process_group.world_size)
            gather_fn = process_group.gather_metadata
        else:
            if not dist.is_initialized():
                raise RuntimeError("initialize torch.distributed before creating an IPC TpGraphCommunicator")
            rank = int(dist.get_rank(process_group))
            world_size = int(dist.get_world_size(process_group))
            gather_fn = lambda payload: gather_process_metadata(payload, process_group)

        if not 1 <= world_size <= 8:
            raise ValueError("TpGraphCommunicator IPC supports 1..8 intra-node TP ranks")

        handle, local_ticket = c_ext.tp_create_ipc_channel(
            world_size, rank, dev_idx, max_elements, num_slots, spin_limit
        )
        try:
            gathered = gather_fn((bytes(local_ticket), int(max_elements), int(num_slots)))
            if any((m, s) != (max_elements, num_slots) for _, m, s in gathered):
                raise ValueError("TpGraphCommunicator ranks disagree on max_elements or num_slots")
            joined_tickets = b"".join(t for t, _, _ in gathered)
            comm_tensor = c_ext.tp_connect_ipc_channel(handle, world_size, dev_idx, joined_tickets)
        except Exception:
            c_ext.tp_destroy_channel(handle)
            raise
        return cls(
            mode="ipc",
            world_size=world_size,
            devices=(dev_idx,),
            handles=[handle],
            comm_tensors=(comm_tensor,),
            max_elements=max_elements,
            num_slots=num_slots,
            p2p_direct=True,
            rank=rank,
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("TpGraphCommunicator is closed")

    def allocate_slot(self, elements: int | None = None) -> int:
        """Reserve the next distinct collective slot ID ``0..num_slots-1``."""
        with self._lock:
            self._check_open()
            if elements is not None and (type(elements) is not int or not 1 <= elements <= self.max_elements):
                raise ValueError(
                    f"TP collective payload ({elements} elements) exceeds communicator max_elements={self.max_elements}"
                )
            if self._next_slot >= self.num_slots:
                raise OverflowError(
                    f"TpGraphCommunicator slot budget ({self.num_slots}) exhausted; increase num_slots"
                )
            slot = self._next_slot
            self._next_slot += 1
            return slot

    def comm_tensor(self, local_rank: int = 0) -> torch.Tensor:
        with self._lock:
            self._check_open()
            if self.mode == "ipc":
                if local_rank not in (0, self.rank):
                    raise ValueError(f"IPC communicator owns rank {self.rank} only (got {local_rank})")
                return self._comm_tensors[0]
            if not 0 <= local_rank < len(self._comm_tensors):
                raise ValueError(f"local_rank {local_rank} out of range 0..{len(self._comm_tensors) - 1}")
            return self._comm_tensors[local_rank]

    def error_counts(self) -> tuple[int, ...]:
        """Read back GPU-recorded barrier/validation error counters per local rank."""
        with self._lock:
            self._check_open()
            return tuple(int(t.cpu()[6].item()) for t in self._comm_tensors)

    def check_errors(self) -> None:
        counts = self.error_counts()
        if any(c != 0 for c in counts):
            raise RuntimeError(f"TP StaticGraph collective recorded GPU barrier/protocol errors: {counts}")

    def reset_barriers(self) -> None:
        c_ext = _get_c_ext()
        with self._lock:
            self._check_open()
            for handle in self._handles:
                if handle and c_ext is not None:
                    c_ext.tp_reset_channel(handle)
            for tensor in self._comm_tensors:
                host_words = tensor.cpu()
                host_words[6] = 0
                tensor.copy_(host_words)

    def close(self) -> None:
        c_ext = _get_c_ext()
        with self._lock:
            if self._closed:
                return
            for idx, handle in enumerate(self._handles):
                if handle and c_ext is not None and hasattr(c_ext, "tp_destroy_channel"):
                    c_ext.tp_destroy_channel(handle)
                self._handles[idx] = 0
            self._comm_tensors = ()
            self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()


class MultiDeviceStaticGraph:
    """Coordinated multi-GPU ``StaticGraph`` ensemble with concurrent native replay."""

    def __init__(
        self,
        graphs: Sequence[Any],
        *,
        communicator: TpGraphCommunicator | None = None,
        own_communicator: bool = False,
    ):
        from ._graph import StaticGraph

        graphs = tuple(graphs)
        if not 1 <= len(graphs) <= 8 or any(not isinstance(g, StaticGraph) for g in graphs):
            raise ValueError("MultiDeviceStaticGraph requires 1..8 StaticGraph instances")
        devices = tuple(g._device for g in graphs)
        if len(set(devices)) != len(devices):
            raise ValueError("MultiDeviceStaticGraph requires each StaticGraph on a distinct RUDA device")
        if any(g._training for g in graphs):
            raise ValueError("MultiDeviceStaticGraph supports inference StaticGraph instances only")
        if communicator is not None and not communicator.p2p_direct and len(graphs) > 1:
            raise RuntimeError(
                "Direct P2P peer access is unavailable across selected GPUs; in-graph P2P TP barriers cannot run"
            )
        self._graphs = graphs
        self.devices = devices
        self.world_size = len(graphs)
        self.communicator = communicator
        self._own_communicator = bool(own_communicator)
        self._lock = RLock()
        self._closed = False
        c_ext = _get_c_ext()
        if c_ext is not None and hasattr(c_ext, "NativeTpRunner"):
            self._runner = c_ext.NativeTpRunner([g._native for g in graphs])
        else:
            self._runner = None

    @classmethod
    def build_symmetric(
        cls,
        per_rank_inputs: Sequence[Mapping[str, torch.Tensor]],
        nodes: Sequence[GraphOp] | Callable[[int], Sequence[GraphOp]],
        *,
        outputs: Sequence[str] | None = None,
        communicator: TpGraphCommunicator | None = None,
        comm_input_name: str | None = None,
        optimize: bool = True,
        reuse_workspace: bool = True,
        infer_dependencies: bool = False,
        track_completion: bool = False,
        workspace_pools: Sequence[Any] | None = None,
    ) -> "MultiDeviceStaticGraph":
        from ._graph import StaticGraph

        if not 1 <= len(per_rank_inputs) <= 8:
            raise ValueError("build_symmetric requires 1..8 rank input mappings")
        if workspace_pools is not None and len(workspace_pools) != len(per_rank_inputs):
            raise ValueError("workspace_pools length must match per_rank_inputs")
        graphs = []
        try:
            for rank, rank_inputs in enumerate(per_rank_inputs):
                merged = dict(rank_inputs)
                if comm_input_name is not None:
                    if communicator is None:
                        raise ValueError("comm_input_name requires a TpGraphCommunicator")
                    merged[comm_input_name] = communicator.comm_tensor(rank)
                rank_nodes = nodes(rank) if callable(nodes) else nodes
                dev = next(iter(merged.values())).device
                pool = workspace_pools[rank] if workspace_pools is not None else None
                graphs.append(
                    StaticGraph(
                        merged,
                        rank_nodes,
                        outputs=outputs,
                        optimize=optimize,
                        reuse_workspace=reuse_workspace,
                        infer_dependencies=infer_dependencies,
                        track_completion=track_completion,
                        device=dev,
                        workspace_pool=pool,
                    )
                )
            return cls(graphs, communicator=communicator)
        except Exception:
            for g in graphs:
                g.close()
            raise

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("MultiDeviceStaticGraph is closed")

    def replay(self) -> tuple[dict[str, torch.Tensor], ...]:
        """Concurrently replay all rank ``CUgraphExec`` instances across ``ruda:0..W-1``."""
        with self._lock:
            self._check_open()
            for g in self._graphs:
                g._check()
                g._check_bindings()
            if self._runner is not None:
                self._runner.run(False)
                return tuple(dict(g._outputs) for g in self._graphs)
            return tuple(g.replay() for g in self._graphs)

    def run_eager(self) -> tuple[dict[str, torch.Tensor], ...]:
        with self._lock:
            self._check_open()
            for g in self._graphs:
                g._check()
                g._check_bindings()
            if self._runner is not None:
                self._runner.run(True)
                return tuple(dict(g._outputs) for g in self._graphs)
            return tuple(g.run_eager() for g in self._graphs)

    def synchronize(self) -> None:
        with self._lock:
            self._check_open()
            if self._runner is not None:
                self._runner.synchronize()
            else:
                for g in self._graphs:
                    g.synchronize()

    @property
    def graphs(self) -> tuple[Any, ...]:
        return self._graphs

    @property
    def info(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "devices": tuple(str(d) for d in self.devices),
            "native_parallel_runner": self._runner is not None,
            "p2p_direct": None if self.communicator is None else self.communicator.p2p_direct,
            "per_rank": tuple(g.info for g in self._graphs),
            "closed": self._closed,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._runner is not None:
                self._runner.close()
                self._runner = None
            for g in self._graphs:
                g.close()
            if self._own_communicator and self.communicator is not None:
                self.communicator.close()
            self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class TensorParallelLayerWeights:
    """Unsharded Transformer decoder layer weights ``[out_features, in_features]``."""

    input_norm_weight: torch.Tensor
    q_proj_weight: torch.Tensor
    k_proj_weight: torch.Tensor
    v_proj_weight: torch.Tensor
    o_proj_weight: torch.Tensor
    post_attention_norm_weight: torch.Tensor
    gate_proj_weight: torch.Tensor
    up_proj_weight: torch.Tensor
    down_proj_weight: torch.Tensor
    q_proj_bias: torch.Tensor | None = None
    k_proj_bias: torch.Tensor | None = None
    v_proj_bias: torch.Tensor | None = None
    q_proj_scale: torch.Tensor | None = None
    k_proj_scale: torch.Tensor | None = None
    v_proj_scale: torch.Tensor | None = None
    o_proj_scale: torch.Tensor | None = None
    gate_proj_scale: torch.Tensor | None = None
    up_proj_scale: torch.Tensor | None = None
    down_proj_scale: torch.Tensor | None = None


def quantize_tp_layer_weights_fp8(
    layer: TensorParallelLayerWeights,
    *,
    block_size: tuple[int, int] = (128, 128),
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> TensorParallelLayerWeights:
    """Quantize a floating ``TensorParallelLayerWeights`` into 2D block-scaled FP8 weights + FP32 scales."""
    if fp8_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(f"unsupported FP8 weight dtype {fp8_dtype}")
    br_req, bc_req = int(block_size[0]), int(block_size[1])
    if br_req < 1 or bc_req < 1:
        raise ValueError("FP8 block_size dimensions must be positive")
    fp8_max = float(torch.finfo(fp8_dtype).max)

    def _quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if w.ndim != 2:
            raise ValueError("expected 2D linear weight matrix")
        rows, cols = int(w.shape[0]), int(w.shape[1])
        br = math.gcd(rows, br_req)
        bc = math.gcd(cols, bc_req)
        wf = w.detach().float().reshape(rows // br, br, cols // bc, bc)
        amax = wf.abs().amax(dim=(1, 3))
        scale = torch.where(amax > 0.0, amax / fp8_max, torch.ones_like(amax)).to(torch.float32).contiguous()
        inv = (1.0 / scale).unsqueeze(1).unsqueeze(3)
        q = (wf * inv).clamp(-fp8_max, fp8_max).reshape(rows, cols).to(fp8_dtype).contiguous()
        return q, scale

    qw, qs = _quant(layer.q_proj_weight)
    kw, ks = _quant(layer.k_proj_weight)
    vw, vs = _quant(layer.v_proj_weight)
    ow, os = _quant(layer.o_proj_weight)
    gw, gs = _quant(layer.gate_proj_weight)
    uw, us = _quant(layer.up_proj_weight)
    dw, ds = _quant(layer.down_proj_weight)
    return TensorParallelLayerWeights(
        input_norm_weight=layer.input_norm_weight,
        q_proj_weight=qw,
        k_proj_weight=kw,
        v_proj_weight=vw,
        o_proj_weight=ow,
        post_attention_norm_weight=layer.post_attention_norm_weight,
        gate_proj_weight=gw,
        up_proj_weight=uw,
        down_proj_weight=dw,
        q_proj_bias=layer.q_proj_bias,
        k_proj_bias=layer.k_proj_bias,
        v_proj_bias=layer.v_proj_bias,
        q_proj_scale=qs,
        k_proj_scale=ks,
        v_proj_scale=vs,
        o_proj_scale=os,
        gate_proj_scale=gs,
        up_proj_scale=us,
        down_proj_scale=ds,
    )


def shard_tp_layer_weights(
    layer: TensorParallelLayerWeights,
    *,
    rank: int,
    world_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device | str | int | None = None,
) -> dict[str, torch.Tensor]:
    """Shard one Transformer layer's weights for ``rank`` in ``0..world_size-1``.

    Supports both MHA/GQA where ``num_kv_heads >= world_size`` (sharded KV heads)
    and high-TP GQA/MQA where ``world_size % num_kv_heads == 0`` (replicated KV heads).
    """
    if not 1 <= world_size <= 8 or not 0 <= rank < world_size:
        raise ValueError("TP sharding requires 1 <= world_size <= 8 and 0 <= rank < world_size")
    if num_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError("invalid attention head geometry")
    if num_heads % world_size != 0:
        raise ValueError("num_heads must be divisible by TP world_size")
    if num_kv_heads % world_size != 0 and world_size % num_kv_heads != 0:
        raise ValueError("num_kv_heads must either be divisible by TP world_size or divide TP world_size")

    hidden = num_heads * head_dim
    local_q_heads = num_heads // world_size
    q_width = local_q_heads * head_dim
    q_start = rank * q_width

    if num_kv_heads >= world_size:
        local_kv_heads = num_kv_heads // world_size
        kv_rank = rank
    else:
        local_kv_heads = 1
        kv_rank = rank // (world_size // num_kv_heads)
    kv_width = local_kv_heads * head_dim
    kv_start = kv_rank * kv_width

    inter = layer.gate_proj_weight.shape[0]
    if inter % world_size != 0 or layer.up_proj_weight.shape != (inter, hidden) or layer.down_proj_weight.shape != (hidden, inter):
        raise ValueError("MLP intermediate dimension must be divisible by TP world_size and match hidden size")
    local_inter = inter // world_size
    mlp_start = rank * local_inter

    def _move(t: torch.Tensor) -> torch.Tensor:
        out = t.detach().contiguous().clone()
        return out if device is None else out.to(device=device)

    sharded = {
        "in_norm": _move(layer.input_norm_weight),
        "q_w": _move(layer.q_proj_weight.narrow(0, q_start, q_width)),
        "k_w": _move(layer.k_proj_weight.narrow(0, kv_start, kv_width)),
        "v_w": _move(layer.v_proj_weight.narrow(0, kv_start, kv_width)),
        "o_w": _move(layer.o_proj_weight.narrow(1, q_start, q_width)),
        "post_norm": _move(layer.post_attention_norm_weight),
        "gate_w": _move(layer.gate_proj_weight.narrow(0, mlp_start, local_inter)),
        "up_w": _move(layer.up_proj_weight.narrow(0, mlp_start, local_inter)),
        "down_w": _move(layer.down_proj_weight.narrow(1, mlp_start, local_inter)),
    }
    if layer.q_proj_bias is not None:
        sharded["q_b"] = _move(layer.q_proj_bias.narrow(0, q_start, q_width))
    if layer.k_proj_bias is not None:
        sharded["k_b"] = _move(layer.k_proj_bias.narrow(0, kv_start, kv_width))
    if layer.v_proj_bias is not None:
        sharded["v_b"] = _move(layer.v_proj_bias.narrow(0, kv_start, kv_width))

    def _shard_scale(
        weight: torch.Tensor, scale: torch.Tensor | None, axis: int, start: int, length: int
    ) -> torch.Tensor | None:
        if scale is None:
            return None
        if scale.ndim != 2 or scale.dtype != torch.float32:
            raise ValueError("FP8 block scale must be a 2D float32 tensor")
        if weight.shape[0] % scale.shape[0] != 0 or weight.shape[1] % scale.shape[1] != 0:
            raise ValueError("FP8 block scale grid must evenly divide weight dimensions")
        block = int(weight.shape[axis]) // int(scale.shape[axis])
        if start % block != 0 or length % block != 0:
            raise ValueError(
                f"TP shard [{start}:{start + length}] on axis {axis} is not aligned to FP8 scale block {block}"
            )
        return _move(scale.narrow(axis, start // block, length // block))

    scale_specs = (
        ("q_s", layer.q_proj_weight, layer.q_proj_scale, 0, q_start, q_width),
        ("k_s", layer.k_proj_weight, layer.k_proj_scale, 0, kv_start, kv_width),
        ("v_s", layer.v_proj_weight, layer.v_proj_scale, 0, kv_start, kv_width),
        ("o_s", layer.o_proj_weight, layer.o_proj_scale, 1, q_start, q_width),
        ("gate_s", layer.gate_proj_weight, layer.gate_proj_scale, 0, mlp_start, local_inter),
        ("up_s", layer.up_proj_weight, layer.up_proj_scale, 0, mlp_start, local_inter),
        ("down_s", layer.down_proj_weight, layer.down_proj_scale, 1, mlp_start, local_inter),
    )
    for key, w_full, s_full, ax, st, ln in scale_specs:
        s_part = _shard_scale(w_full, s_full, ax, st, ln)
        if s_part is not None:
            sharded[key] = s_part
    return sharded


def build_tp_decode_graph_ops(
    *,
    num_layers: int,
    batch_size: int,
    seq_len: int,
    cache_len: int,
    hidden_size: int,
    local_q_heads: int,
    local_kv_heads: int,
    head_dim: int,
    has_qkv_bias: bool = False,
    has_final_norm: bool = True,
    has_lm_head: bool = True,
    rms_norm_eps: float = 1e-6,
    attention_scale: float | None = None,
    slot_allocator: Callable[[int], int] | None = None,
) -> tuple[tuple[GraphOp, ...], str]:
    """Construct the pure single-rank ``StaticGraph`` DAG for ``num_layers`` TP decode layers.

    Every layer fuses Q/K/V projections, half-rotated RoPE, KV cache concat/GQA
    attention, O-proj + in-graph ``tp_residual_all_reduce``, SwiGLU MLP, and
    Down-proj + in-graph ``tp_residual_all_reduce`` into one fixed-address graph.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    if batch_size < 1 or seq_len < 1 or cache_len < 0:
        raise ValueError("invalid batch_size, seq_len or cache_len")
    if local_q_heads < 1 or local_kv_heads < 1 or local_q_heads % local_kv_heads != 0:
        raise ValueError("local_q_heads must be divisible by local_kv_heads")
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head_dim >= 2")

    tokens = batch_size * seq_len
    total_len = cache_len + seq_len
    q_width = local_q_heads * head_dim
    kv_width = local_kv_heads * head_dim
    gqa_repeats = local_q_heads // local_kv_heads
    scale = (head_dim ** -0.5) if attention_scale is None else float(attention_scale)
    perm_0213 = _pack_perm((0, 2, 1, 3))
    next_slot = (lambda _elems, _c=[0]: (_c.__setitem__(0, _c[0] + 1) or _c[0] - 1)) if slot_allocator is None else slot_allocator

    ops: list[GraphOp] = []
    cur = "hidden"  # shape: [tokens, hidden_size]
    for idx in range(num_layers):
        p = f"l{idx}"
        norm1 = f"{p}_in_norm_out"
        ops.append(GraphOp.rms_norm(norm1, cur, f"{p}_in_norm", eps=rms_norm_eps))

        q_mm = f"{p}_q_mm"
        k_mm = f"{p}_k_mm"
        v_mm = f"{p}_v_mm"
        ops.append(GraphOp("mm_rhs_transposed", q_mm, norm1, f"{p}_q_w"))
        ops.append(GraphOp("mm_rhs_transposed", k_mm, norm1, f"{p}_k_w"))
        ops.append(GraphOp("mm_rhs_transposed", v_mm, norm1, f"{p}_v_w"))
        if has_qkv_bias:
            ops.append(GraphOp("add_broadcast", f"{p}_q_b_out", q_mm, f"{p}_q_b", 1.0))
            ops.append(GraphOp("add_broadcast", f"{p}_k_b_out", k_mm, f"{p}_k_b", 1.0))
            ops.append(GraphOp("add_broadcast", f"{p}_v_b_out", v_mm, f"{p}_v_b", 1.0))
            q_mm, k_mm, v_mm = f"{p}_q_b_out", f"{p}_k_b_out", f"{p}_v_b_out"

        # Reshape to [B, S, H, D] -> permute [B, H, S, D] -> apply half-rotated RoPE
        ops.append(GraphOp("reshape_copy", f"{p}_q_4d", q_mm, shape=(batch_size, seq_len, local_q_heads, head_dim)))
        ops.append(GraphOp("permute_copy", f"{p}_q_bh", f"{p}_q_4d", scalar=perm_0213, shape=(batch_size, local_q_heads, seq_len, head_dim)))
        ops.append(GraphOp("rotary_add", f"{p}_q_rope", f"{p}_q_bh", "cos", third="sin"))

        ops.append(GraphOp("reshape_copy", f"{p}_k_4d", k_mm, shape=(batch_size, seq_len, local_kv_heads, head_dim)))
        ops.append(GraphOp("permute_copy", f"{p}_k_bh", f"{p}_k_4d", scalar=perm_0213, shape=(batch_size, local_kv_heads, seq_len, head_dim)))
        ops.append(GraphOp("rotary_add", f"{p}_k_rope", f"{p}_k_bh", "cos", third="sin"))

        ops.append(GraphOp("reshape_copy", f"{p}_v_4d", v_mm, shape=(batch_size, seq_len, local_kv_heads, head_dim)))
        ops.append(GraphOp("permute_copy", f"{p}_v_bh", f"{p}_v_4d", scalar=perm_0213, shape=(batch_size, local_kv_heads, seq_len, head_dim)))

        if cache_len > 0:
            k_full = f"{p}_k_full"
            v_full = f"{p}_v_full"
            ops.append(GraphOp("cat", k_full, f"{p}_k_cache", f"{p}_k_rope", scalar=2.0))
            ops.append(GraphOp("cat", v_full, f"{p}_v_cache", f"{p}_v_bh", scalar=2.0))
        else:
            k_full = f"{p}_k_rope"
            v_full = f"{p}_v_bh"

        if gqa_repeats > 1:
            k_heads = f"{p}_k_rep"
            v_heads = f"{p}_v_rep"
            ops.append(
                GraphOp(
                    "repeat_interleave_copy",
                    k_heads,
                    k_full,
                    scalar=1.0,
                    shape=(batch_size, local_q_heads, total_len, head_dim),
                )
            )
            ops.append(
                GraphOp(
                    "repeat_interleave_copy",
                    v_heads,
                    v_full,
                    scalar=1.0,
                    shape=(batch_size, local_q_heads, total_len, head_dim),
                )
            )
        else:
            k_heads = k_full
            v_heads = v_full

        bh = batch_size * local_q_heads
        ops.append(GraphOp("reshape_copy", f"{p}_q_3d", f"{p}_q_rope", shape=(bh, seq_len, head_dim)))
        ops.append(GraphOp("reshape_copy", f"{p}_k_3d", k_heads, shape=(bh, total_len, head_dim)))
        ops.append(GraphOp("reshape_copy", f"{p}_v_3d", v_heads, shape=(bh, total_len, head_dim)))

        ops.append(GraphOp("bmm_rhs_transposed", f"{p}_scores", f"{p}_q_3d", f"{p}_k_3d"))
        ops.append(GraphOp("mul_scalar", f"{p}_scaled", f"{p}_scores", scalar=scale))
        ops.append(GraphOp("add_broadcast", f"{p}_masked", f"{p}_scaled", "attn_mask", 1.0))
        ops.append(GraphOp("softmax", f"{p}_probs", f"{p}_masked", scalar=2.0))
        ops.append(GraphOp("bmm", f"{p}_ctx_3d", f"{p}_probs", f"{p}_v_3d"))

        ops.append(GraphOp("reshape_copy", f"{p}_ctx_4d", f"{p}_ctx_3d", shape=(batch_size, local_q_heads, seq_len, head_dim)))
        ops.append(GraphOp("permute_copy", f"{p}_ctx_bs", f"{p}_ctx_4d", scalar=perm_0213, shape=(batch_size, seq_len, local_q_heads, head_dim)))
        ops.append(GraphOp("reshape_copy", f"{p}_ctx_2d", f"{p}_ctx_bs", shape=(tokens, q_width)))

        ops.append(GraphOp("mm_rhs_transposed", f"{p}_o_partial", f"{p}_ctx_2d", f"{p}_o_w"))
        attn_slot = next_slot(tokens * hidden_size)
        h_mid = f"{p}_h_mid"
        ops.append(GraphOp.tp_residual_all_reduce(h_mid, f"{p}_o_partial", cur, "comm", slot=attn_slot))

        norm2 = f"{p}_post_norm_out"
        ops.append(GraphOp.rms_norm(norm2, h_mid, f"{p}_post_norm", eps=rms_norm_eps))
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_gate", norm2, f"{p}_gate_w"))
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_up", norm2, f"{p}_up_w"))
        ops.append(GraphOp.silu_mul(f"{p}_swiglu", f"{p}_gate", f"{p}_up"))
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_down_partial", f"{p}_swiglu", f"{p}_down_w"))

        mlp_slot = next_slot(tokens * hidden_size)
        cur = f"{p}_h_out"
        ops.append(GraphOp.tp_residual_all_reduce(cur, f"{p}_down_partial", h_mid, "comm", slot=mlp_slot))

    if has_final_norm:
        ops.append(GraphOp.rms_norm("final_norm_out", cur, "final_norm", eps=rms_norm_eps))
        cur = "final_norm_out"
    if has_lm_head:
        ops.append(GraphOp("mm_rhs_transposed", "logits_2d", cur, "lm_head"))
        cur = "logits_2d"

    return tuple(ops), cur


def reference_tp_decode_forward(
    hidden: torch.Tensor,
    layers: Sequence[TensorParallelLayerWeights],
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_mask: torch.Tensor,
    k_caches: Sequence[torch.Tensor] | None = None,
    v_caches: Sequence[torch.Tensor] | None = None,
    final_norm_weight: torch.Tensor | None = None,
    lm_head_weight: torch.Tensor | None = None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float = 1e-6,
    world_size: int = 1,
) -> torch.Tensor:
    """Exact PyTorch mathematical reference simulating ``world_size``-way TP sharding & rounding."""
    batch_size, seq_len, hidden_size = hidden.shape
    tokens = batch_size * seq_len
    dtype = hidden.dtype
    scale = head_dim ** -0.5

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + rms_norm_eps)
        return (normed.to(dtype) * w) if dtype == torch.float32 else (normed * w.float()).to(dtype)

    def _rope(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        a = (x1.float() * cos[..., :half].float()).to(dtype)
        b = ((-x2.float()) * sin[..., :half].float()).to(dtype)
        c = (x2.float() * cos[..., half:].float()).to(dtype)
        d = (x1.float() * sin[..., half:].float()).to(dtype)
        lo = (a.float() + b.float()).to(dtype)
        hi = (c.float() + d.float()).to(dtype)
        return torch.cat((lo, hi), dim=-1)

    cur = hidden.reshape(tokens, hidden_size)
    per_rank_shards = [
        [
            shard_tp_layer_weights(
                layer,
                rank=r,
                world_size=world_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
            for r in range(world_size)
        ]
        for layer in layers
    ]
    local_q_heads = num_heads // world_size
    local_kv_heads = (num_kv_heads // world_size) if num_kv_heads >= world_size else 1
    gqa_repeats = local_q_heads // local_kv_heads

    for idx, rank_shards in enumerate(per_rank_shards):
        norm1 = _rms(cur, layers[idx].input_norm_weight)
        o_partials = []
        for r, s in enumerate(rank_shards):
            q = norm1 @ s["q_w"].t()
            k = norm1 @ s["k_w"].t()
            v = norm1 @ s["v_w"].t()
            if "q_b" in s:
                q = q + s["q_b"]
                k = k + s["k_b"]
                v = v + s["v_b"]
            q_bh = _rope(q.reshape(batch_size, seq_len, local_q_heads, head_dim).permute(0, 2, 1, 3))
            k_bh = _rope(k.reshape(batch_size, seq_len, local_kv_heads, head_dim).permute(0, 2, 1, 3))
            v_bh = v.reshape(batch_size, seq_len, local_kv_heads, head_dim).permute(0, 2, 1, 3)

            if k_caches is not None and v_caches is not None:
                kv_rank = r if num_kv_heads >= world_size else (r // (world_size // num_kv_heads))
                kv_offset = kv_rank * local_kv_heads
                kc = k_caches[idx][:, kv_offset : kv_offset + local_kv_heads]
                vc = v_caches[idx][:, kv_offset : kv_offset + local_kv_heads]
                k_full = torch.cat((kc, k_bh), dim=2)
                v_full = torch.cat((vc, v_bh), dim=2)
            else:
                k_full, v_full = k_bh, v_bh

            if gqa_repeats > 1:
                k_heads = k_full.repeat_interleave(gqa_repeats, dim=1)
                v_heads = v_full.repeat_interleave(gqa_repeats, dim=1)
            else:
                k_heads, v_heads = k_full, v_full

            bh = batch_size * local_q_heads
            scores = torch.bmm(
                q_bh.reshape(bh, seq_len, head_dim),
                k_heads.reshape(bh, -1, head_dim).transpose(1, 2),
            )
            probs = torch.softmax((scores * scale + attn_mask).float(), dim=-1).to(dtype)
            ctx = torch.bmm(probs, v_heads.reshape(bh, -1, head_dim))
            ctx_2d = ctx.reshape(batch_size, local_q_heads, seq_len, head_dim).permute(0, 2, 1, 3).reshape(tokens, -1)
            o_partials.append(ctx_2d @ s["o_w"].t())

        attn_reduced = torch.stack([p.float() for p in o_partials], dim=0).sum(dim=0).to(dtype)
        h_mid = (attn_reduced.float() + cur.float()).to(dtype)

        norm2 = _rms(h_mid, layers[idx].post_attention_norm_weight)
        down_partials = []
        for s in rank_shards:
            gate = norm2 @ s["gate_w"].t()
            up = norm2 @ s["up_w"].t()
            act = torch.nn.functional.silu(gate).to(dtype) * up
            down_partials.append(act @ s["down_w"].t())

        mlp_reduced = torch.stack([p.float() for p in down_partials], dim=0).sum(dim=0).to(dtype)
        cur = (mlp_reduced.float() + h_mid.float()).to(dtype)

    if final_norm_weight is not None:
        cur = _rms(cur, final_norm_weight)
    if lm_head_weight is not None:
        cur = cur @ lm_head_weight.t()
    return cur.reshape(batch_size, seq_len, -1)


class TensorParallelDecodeGraph:
    """End-to-end Multi-GPU Low-Latency TP Transformer Decode ``StaticGraph`` engine."""

    def __init__(
        self,
        layers: Sequence[TensorParallelLayerWeights],
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        batch_size: int = 1,
        seq_len: int = 1,
        cache_len: int = 0,
        final_norm_weight: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        rms_norm_eps: float = 1e-6,
        devices: Sequence[int | str | torch.device] | None = None,
        communicator: TpGraphCommunicator | None = None,
        optimize: bool = True,
        reuse_workspace: bool = True,
    ):
        if not layers:
            raise ValueError("TensorParallelDecodeGraph requires at least one layer")
        hidden_size = num_heads * head_dim
        dtype = layers[0].input_norm_weight.dtype
        tokens = batch_size * seq_len
        total_len = cache_len + seq_len

        own_comm = communicator is None
        if communicator is None:
            communicator = TpGraphCommunicator.from_devices(
                devices,
                max_elements=max(tokens * hidden_size, 1024),
                num_slots=max(2 * len(layers) + 4, 16),
            )
        world_size = communicator.world_size
        local_q_heads = num_heads // world_size
        local_kv_heads = (num_kv_heads // world_size) if num_kv_heads >= world_size else 1
        has_bias = layers[0].q_proj_bias is not None

        nodes, output_name = build_tp_decode_graph_ops(
            num_layers=len(layers),
            batch_size=batch_size,
            seq_len=seq_len,
            cache_len=cache_len,
            hidden_size=hidden_size,
            local_q_heads=local_q_heads,
            local_kv_heads=local_kv_heads,
            head_dim=head_dim,
            has_qkv_bias=has_bias,
            has_final_norm=final_norm_weight is not None,
            has_lm_head=lm_head_weight is not None,
            rms_norm_eps=rms_norm_eps,
            slot_allocator=communicator.allocate_slot,
        )

        self.batch_size = batch_size
        self.seq_len = seq_len
        self.cache_len = cache_len
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.local_q_heads = local_q_heads
        self.local_kv_heads = local_kv_heads
        self.output_name = output_name
        self._rank_inputs: list[dict[str, torch.Tensor]] = []

        try:
            for rank, dev_idx in enumerate(communicator.devices):
                dev = torch.device("ruda", dev_idx)
                bindings: dict[str, torch.Tensor] = {
                    "hidden": torch.zeros((tokens, hidden_size), dtype=dtype).to(device=dev),
                    "cos": torch.ones((1, 1, seq_len, head_dim), dtype=dtype).to(device=dev),
                    "sin": torch.zeros((1, 1, seq_len, head_dim), dtype=dtype).to(device=dev),
                    "attn_mask": torch.zeros((1, seq_len, total_len), dtype=dtype).to(device=dev),
                    "comm": communicator.comm_tensor(rank),
                }
                for l_idx, layer in enumerate(layers):
                    p = f"l{l_idx}"
                    sharded = shard_tp_layer_weights(
                        layer,
                        rank=rank,
                        world_size=world_size,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        device=dev,
                    )
                    for key, val in sharded.items():
                        bindings[f"{p}_{key}"] = val
                    if cache_len > 0:
                        bindings[f"{p}_k_cache"] = torch.zeros(
                            (batch_size, local_kv_heads, cache_len, head_dim), dtype=dtype
                        ).to(device=dev)
                        bindings[f"{p}_v_cache"] = torch.zeros(
                            (batch_size, local_kv_heads, cache_len, head_dim), dtype=dtype
                        ).to(device=dev)
                if final_norm_weight is not None:
                    bindings["final_norm"] = final_norm_weight.detach().contiguous().to(device=dev)
                if lm_head_weight is not None:
                    bindings["lm_head"] = lm_head_weight.detach().contiguous().to(device=dev)
                self._rank_inputs.append(bindings)

            self.engine = MultiDeviceStaticGraph.build_symmetric(
                self._rank_inputs,
                nodes,
                outputs=(output_name,),
                communicator=communicator,
                optimize=optimize,
                reuse_workspace=reuse_workspace,
            )
            self.engine._own_communicator = own_comm
        except Exception:
            if own_comm:
                communicator.close()
            raise

    def step(
        self,
        hidden: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        k_caches: Sequence[torch.Tensor] | None = None,
        v_caches: Sequence[torch.Tensor] | None = None,
        eager: bool = False,
    ) -> torch.Tensor:
        """Update fixed input buffers across TP ranks and replay the full-model CUDA Graph."""
        flat_hidden = hidden.reshape(self.batch_size * self.seq_len, self.hidden_size).contiguous()
        world = self.engine.world_size
        for rank, bindings in enumerate(self._rank_inputs):
            bindings["hidden"].copy_(flat_hidden)
            if cos is not None:
                bindings["cos"].copy_(cos.reshape(1, 1, self.seq_len, self.head_dim).contiguous())
            if sin is not None:
                bindings["sin"].copy_(sin.reshape(1, self.seq_len, self.head_dim).reshape(1, 1, self.seq_len, self.head_dim).contiguous())
            if attn_mask is not None:
                bindings["attn_mask"].copy_(attn_mask.reshape(1, self.seq_len, self.cache_len + self.seq_len).contiguous())
            if self.cache_len > 0 and k_caches is not None and v_caches is not None:
                kv_rank = rank if self.num_kv_heads >= world else (rank // (world // self.num_kv_heads))
                kv_offset = kv_rank * self.local_kv_heads
                for l_idx, (kc, vc) in enumerate(zip(k_caches, v_caches, strict=True)):
                    bindings[f"l{l_idx}_k_cache"].copy_(kc[:, kv_offset : kv_offset + self.local_kv_heads].contiguous())
                    bindings[f"l{l_idx}_v_cache"].copy_(vc[:, kv_offset : kv_offset + self.local_kv_heads].contiguous())

        outputs = self.engine.run_eager() if eager else self.engine.replay()
        out0 = outputs[0][self.output_name]
        return out0.reshape(self.batch_size, self.seq_len, -1)

    def synchronize(self) -> None:
        self.engine.synchronize()

    @property
    def info(self) -> dict[str, Any]:
        return self.engine.info

    def close(self) -> None:
        self.engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
