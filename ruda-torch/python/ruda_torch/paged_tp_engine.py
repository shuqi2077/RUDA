"""Production Paged-KV Multi-Bucket Tensor-Parallel StaticGraph Decode Engine.

Closes the gap between fixed-shape ``StaticGraph`` capture and dynamic online LLM serving:
1. ``PagedKvPool``: manages fixed-address GPU physical KV page pools
   ``[num_pages, page_size, local_kv_heads, head_dim]`` across ``W`` TP GPUs, dynamic
   block-table allocation/freeing, and the 16-word ``int64`` GPU KV descriptor consumed
   in-graph by ``GraphOp.paged_kv_write`` (op 223) and ``GraphOp.paged_decode_attention`` (op 224).
2. ``build_paged_tp_decode_graph_ops``: compiles up to 200+ Transformer layers into a
   single ``StaticGraph`` per GPU (leveraging 4096-node / 8192-tensor ``scale_api=1``),
   automatically switching between low-latency One-Shot AllReduce (op 220) for small batch
   buckets and high-bandwidth Two-Shot AllReduce (op 222) for large batch buckets.
3. ``BucketingPagedTpDecodeEngine``: pre-captures a bucketed ``MultiDeviceStaticGraph``
   pool ``B in {1, 2, 4, 8, 16, 32, ...}`` sharing ONE set of sharded weights, ONE
   ``PagedKvPool``, and ONE ``GraphWorkspacePool`` per GPU (``1x`` max-bucket workspace VRAM),
   with ``submit_step() -> PendingPagedDecodeStep`` for zero-overhead CPU/GPU overlap scheduling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import sys
from threading import RLock
from typing import Any

import torch

from ._graph_spec import GraphOp
from .device_api import normalize_device_index, query_device_count
from .tp_static_graph import (
    MultiDeviceStaticGraph,
    TensorParallelLayerWeights,
    TpGraphCommunicator,
    _pack_perm,
    shard_tp_layer_weights,
)

PAGED_KV_MAGIC = 0x52554441504B5631  # "RUDAPKV1"
_DTYPE_CODES = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


def _get_c_ext():
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, "_C", None) if pkg is not None else None


class PagedKvPool:
    """Fixed-address physical Paged KV Cache pool + block manager across ``W`` TP devices."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        max_batch_size: int,
        max_seq_len: int,
        devices: Sequence[int | str | torch.device] = (0,),
        dtype: torch.dtype = torch.bfloat16,
    ):
        if dtype not in _DTYPE_CODES:
            raise ValueError(f"PagedKvPool supports float32, float16, or bfloat16 (got {dtype})")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if num_pages < 1 or page_size < 1:
            raise ValueError("num_pages and page_size must be >= 1")
        if not 1 <= head_dim <= 256 or head_dim % 2 != 0:
            raise ValueError("head_dim must be an even integer in 2..256")
        if max_batch_size < 1 or max_seq_len < 1:
            raise ValueError("max_batch_size and max_seq_len must be >= 1")

        world_size = len(devices)
        if not 1 <= world_size <= 8:
            raise ValueError("PagedKvPool requires 1..8 TP devices")
        if num_kv_heads >= world_size:
            if num_kv_heads % world_size != 0:
                raise ValueError(f"num_kv_heads ({num_kv_heads}) must be divisible by world_size ({world_size})")
            local_kv_heads = num_kv_heads // world_size
        else:
            if world_size % num_kv_heads != 0:
                raise ValueError(f"world_size ({world_size}) must be divisible by num_kv_heads ({num_kv_heads})")
            local_kv_heads = 1

        c_ext = _get_c_ext()
        resolved_devices: list[torch.device] = []
        if all(isinstance(d, torch.device) and d.type == "cpu" for d in devices) or (
            all(d == "cpu" for d in devices)
        ):
            resolved_devices = [torch.device("cpu") for _ in devices]
        else:
            count = query_device_count(c_ext)
            for d in devices:
                idx = normalize_device_index(d, allow_none=False, count=count, c_ext=c_ext)
                resolved_devices.append(torch.device("ruda", idx))

        self.num_layers = int(num_layers)
        self.num_pages = int(num_pages)
        self.page_size = int(page_size)
        self.num_kv_heads = int(num_kv_heads)
        self.local_kv_heads = int(local_kv_heads)
        self.head_dim = int(head_dim)
        self.max_batch_size = int(max_batch_size)
        self.max_seq_len = int(max_seq_len)
        self.max_blocks_per_seq = (self.max_seq_len + self.page_size - 1) // self.page_size
        self.world_size = world_size
        self.devices = tuple(resolved_devices)
        self.dtype = dtype
        self.dtype_code = _DTYPE_CODES[dtype]

        self._lock = RLock()
        self._closed = False
        self._free_pages: list[int] = list(range(self.num_pages - 1, -1, -1))
        self._seq_blocks: dict[int, list[int]] = {}
        self._seq_lens: dict[int, int] = {}

        # Allocate pinned-address physical KV pools & metadata buffers on each rank device.
        self.k_pages: list[list[torch.Tensor]] = []
        self.v_pages: list[list[torch.Tensor]] = []
        self.block_tables: list[torch.Tensor] = []
        self.seq_lens: list[torch.Tensor] = []
        self.kv_descriptors: list[list[torch.Tensor]] = []

        page_shape = (self.num_pages, self.page_size, self.local_kv_heads, self.head_dim)
        for rank, dev in enumerate(self.devices):
            bt = torch.zeros((self.max_batch_size, self.max_blocks_per_seq), dtype=torch.int32).to(device=dev)
            sl = torch.zeros((self.max_batch_size,), dtype=torch.int32).to(device=dev)
            self.block_tables.append(bt)
            self.seq_lens.append(sl)

            rank_k: list[torch.Tensor] = []
            rank_v: list[torch.Tensor] = []
            rank_desc: list[torch.Tensor] = []
            for _ in range(self.num_layers):
                kp = torch.empty(page_shape, dtype=dtype, device=dev)
                vp = torch.empty(page_shape, dtype=dtype, device=dev)
                rank_k.append(kp)
                rank_v.append(vp)
                words = self._pack_descriptor_words(
                    k_ptr=kp.data_ptr(),
                    v_ptr=vp.data_ptr(),
                    bt_ptr=bt.data_ptr(),
                    sl_ptr=sl.data_ptr(),
                )
                rank_desc.append(words.to(device=dev))
            self.k_pages.append(rank_k)
            self.v_pages.append(rank_v)
            self.kv_descriptors.append(rank_desc)

    def _pack_descriptor_words(self, *, k_ptr: int, v_ptr: int, bt_ptr: int, sl_ptr: int) -> torch.Tensor:
        words = torch.zeros((16,), dtype=torch.int64)
        words[0] = PAGED_KV_MAGIC
        words[1] = int(k_ptr)
        words[2] = int(v_ptr)
        words[3] = int(bt_ptr)
        words[4] = int(sl_ptr)
        words[5] = self.num_pages
        words[6] = self.page_size
        words[7] = self.max_blocks_per_seq
        words[8] = self.local_kv_heads
        words[9] = self.head_dim
        words[10] = self.max_batch_size
        words[11] = 0
        words[12] = self.dtype_code
        return words

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("PagedKvPool is closed")

    @property
    def available_pages(self) -> int:
        with self._lock:
            return len(self._free_pages)

    def sequence_length(self, seq_id: int) -> int:
        with self._lock:
            if seq_id not in self._seq_lens:
                raise KeyError(f"unknown sequence id {seq_id}")
            return self._seq_lens[seq_id]

    def sequence_blocks(self, seq_id: int) -> tuple[int, ...]:
        with self._lock:
            if seq_id not in self._seq_blocks:
                raise KeyError(f"unknown sequence id {seq_id}")
            return tuple(self._seq_blocks[seq_id])

    def allocate_sequence(self, seq_id: int, initial_tokens: int = 0) -> tuple[int, ...]:
        with self._lock:
            self._check_open()
            if seq_id in self._seq_blocks:
                raise ValueError(f"sequence {seq_id} is already allocated")
            if not 0 <= initial_tokens <= self.max_seq_len:
                raise ValueError(f"initial_tokens ({initial_tokens}) out of range 0..{self.max_seq_len}")
            needed = (initial_tokens + self.page_size - 1) // self.page_size if initial_tokens > 0 else 0
            if needed > len(self._free_pages):
                raise MemoryError(
                    f"PagedKvPool out of pages: needed {needed}, available {len(self._free_pages)}"
                )
            blocks = [self._free_pages.pop() for _ in range(needed)]
            self._seq_blocks[seq_id] = blocks
            self._seq_lens[seq_id] = initial_tokens
            return tuple(blocks)

    def append_tokens(self, seq_id: int, num_new_tokens: int = 1) -> int:
        """Advance ``seq_id`` by ``num_new_tokens``, allocating physical pages on boundary crossings."""
        with self._lock:
            self._check_open()
            if seq_id not in self._seq_blocks:
                raise KeyError(f"unknown sequence id {seq_id}")
            if num_new_tokens < 1:
                raise ValueError("num_new_tokens must be >= 1")
            new_len = self._seq_lens[seq_id] + num_new_tokens
            if new_len > self.max_seq_len:
                raise ValueError(
                    f"sequence {seq_id} length {new_len} exceeds max_seq_len={self.max_seq_len}"
                )
            needed_blocks = (new_len + self.page_size - 1) // self.page_size
            blocks = self._seq_blocks[seq_id]
            extra = needed_blocks - len(blocks)
            if extra > len(self._free_pages):
                raise MemoryError(
                    f"PagedKvPool out of pages growing seq {seq_id}: needed {extra}, available {len(self._free_pages)}"
                )
            for _ in range(extra):
                blocks.append(self._free_pages.pop())
            self._seq_lens[seq_id] = new_len
            return new_len

    def free_sequence(self, seq_id: int) -> None:
        with self._lock:
            blocks = self._seq_blocks.pop(seq_id, None)
            self._seq_lens.pop(seq_id, None)
            if blocks:
                self._free_pages.extend(reversed(blocks))

    def prefill_sequence(
        self,
        seq_id: int,
        k_per_layer: Sequence[torch.Tensor],
        v_per_layer: Sequence[torch.Tensor],
    ) -> None:
        """Populate physical pages for ``seq_id`` from ``[num_kv_heads, prompt_len, head_dim]`` tensors."""
        with self._lock:
            self._check_open()
            if len(k_per_layer) != self.num_layers or len(v_per_layer) != self.num_layers:
                raise ValueError(f"expected {self.num_layers} K/V tensors")
            prompt_len = int(k_per_layer[0].shape[1])
            if seq_id not in self._seq_blocks:
                self.allocate_sequence(seq_id, prompt_len)
            elif self._seq_lens[seq_id] != prompt_len:
                raise ValueError(
                    f"sequence {seq_id} allocated length ({self._seq_lens[seq_id]}) != prompt_len ({prompt_len})"
                )
            blocks = self._seq_blocks[seq_id]

            for l_idx in range(self.num_layers):
                k_src = k_per_layer[l_idx].detach().to(dtype=self.dtype, device="cpu")
                v_src = v_per_layer[l_idx].detach().to(dtype=self.dtype, device="cpu")
                expected_shape = (self.num_kv_heads, prompt_len, self.head_dim)
                if tuple(k_src.shape) != expected_shape or tuple(v_src.shape) != expected_shape:
                    raise ValueError(f"prefill KV layer {l_idx} expected shape {expected_shape}")

                for rank in range(self.world_size):
                    kv_rank = (
                        rank
                        if self.num_kv_heads >= self.world_size
                        else (rank // (self.world_size // self.num_kv_heads))
                    )
                    kv_off = kv_rank * self.local_kv_heads
                    k_rank = k_src[kv_off : kv_off + self.local_kv_heads]  # [local_kv, prompt_len, hd]
                    v_rank = v_src[kv_off : kv_off + self.local_kv_heads]

                    k_pool_cpu = self.k_pages[rank][l_idx].cpu() if self.devices[rank].type != "cpu" else self.k_pages[rank][l_idx]
                    v_pool_cpu = self.v_pages[rank][l_idx].cpu() if self.devices[rank].type != "cpu" else self.v_pages[rank][l_idx]
                    for blk_idx, phys_page in enumerate(blocks):
                        tok_start = blk_idx * self.page_size
                        tok_end = min(tok_start + self.page_size, prompt_len)
                        span = tok_end - tok_start
                        # Page layout is [page_size, local_kv_heads, head_dim]
                        k_pool_cpu[phys_page, :span].copy_(k_rank[:, tok_start:tok_end].permute(1, 0, 2))
                        v_pool_cpu[phys_page, :span].copy_(v_rank[:, tok_start:tok_end].permute(1, 0, 2))
                    if self.devices[rank].type != "cpu":
                        self.k_pages[rank][l_idx].copy_(k_pool_cpu)
                        self.v_pages[rank][l_idx].copy_(v_pool_cpu)

    def stage_batch_metadata(self, seq_ids: Sequence[int], *, bucket_batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Upload ``block_tables`` and ``seq_lens`` for ``seq_ids``, zero-marking padded rows."""
        with self._lock:
            self._check_open()
            active = len(seq_ids)
            if not 1 <= active <= bucket_batch_size <= self.max_batch_size:
                raise ValueError(
                    f"invalid active batch {active} for bucket {bucket_batch_size} (max {self.max_batch_size})"
                )
            bt_cpu = torch.zeros((self.max_batch_size, self.max_blocks_per_seq), dtype=torch.int32)
            sl_cpu = torch.zeros((self.max_batch_size,), dtype=torch.int32)
            for row, seq_id in enumerate(seq_ids):
                if seq_id not in self._seq_blocks:
                    raise KeyError(f"unknown sequence id {seq_id}")
                blocks = self._seq_blocks[seq_id]
                sl_cpu[row] = self._seq_lens[seq_id]
                if blocks:
                    bt_cpu[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
            for rank in range(self.world_size):
                self.block_tables[rank].copy_(bt_cpu)
                self.seq_lens[rank].copy_(sl_cpu)
            return bt_cpu, sl_cpu

    def kv_descriptor(self, rank: int, layer_idx: int) -> torch.Tensor:
        with self._lock:
            self._check_open()
            return self.kv_descriptors[rank][layer_idx]

    def error_counts(self) -> tuple[int, ...]:
        with self._lock:
            self._check_open()
            counts = []
            for rank in range(self.world_size):
                total = sum(int(d.cpu()[11].item()) for d in self.kv_descriptors[rank])
                counts.append(total)
            return tuple(counts)

    def check_errors(self) -> None:
        counts = self.error_counts()
        if any(c != 0 for c in counts):
            raise RuntimeError(f"PagedKvPool recorded GPU descriptor/bounds errors per rank: {counts}")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.k_pages.clear()
            self.v_pages.clear()
            self.block_tables.clear()
            self.seq_lens.clear()
            self.kv_descriptors.clear()
            self._seq_blocks.clear()
            self._seq_lens.clear()
            self._free_pages.clear()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def build_paged_tp_decode_graph_ops(
    *,
    num_layers: int,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    local_q_heads: int,
    local_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float = 1e-6,
    has_qkv_bias: bool = False,
    has_final_norm: bool = True,
    has_lm_head: bool = True,
    comm_name: str = "comm",
    slot_allocator: Callable[[int], int] | None = None,
    slot_offset: int = 0,
    twoshot_threshold: int = 16384,
) -> tuple[list[GraphOp], str]:
    """Construct the Paged-KV multi-layer TP Decode ``StaticGraph`` DAG (supports 1..200+ layers).

    Automatically selects low-latency One-Shot AllReduce (op 220) when ``batch_size * seq_len * hidden_size``
    is ``<= twoshot_threshold``, and switches to high-bandwidth Two-Shot AllReduce (op 222) for larger buckets.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    if batch_size < 1 or seq_len < 1:
        raise ValueError("batch_size and seq_len must be >= 1")
    if local_q_heads < local_kv_heads or local_q_heads % local_kv_heads != 0:
        raise ValueError("local_q_heads must be an integer multiple of local_kv_heads")
    if head_dim % 2 != 0 or not 2 <= head_dim <= 256:
        raise ValueError("head_dim must be an even integer in 2..256 for RoPE + Paged Attention")

    tokens = batch_size * seq_len
    q_width = local_q_heads * head_dim
    kv_width = local_kv_heads * head_dim
    payload = tokens * hidden_size
    attn_scale = 1.0 / math.sqrt(head_dim)

    next_auto_slot = int(slot_offset)

    def _next_slot() -> int:
        nonlocal next_auto_slot
        if slot_allocator is not None:
            return slot_allocator(payload)
        s = next_auto_slot
        next_auto_slot += 1
        return s

    perm_0213 = _pack_perm((0, 2, 1, 3))
    ops: list[GraphOp] = []
    cur = "hidden"

    for l_idx in range(num_layers):
        p = f"l{l_idx}"
        kv_desc = f"{p}_kv_desc"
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

        ops.append(
            GraphOp(
                "reshape_copy",
                f"{p}_q_4d",
                q_mm,
                shape=(batch_size, seq_len, local_q_heads, head_dim),
            )
        )
        ops.append(
            GraphOp(
                "permute_copy",
                f"{p}_q_bhsd",
                f"{p}_q_4d",
                scalar=perm_0213,
                shape=(batch_size, local_q_heads, seq_len, head_dim),
            )
        )
        ops.append(
            GraphOp(
                "reshape_copy",
                f"{p}_k_4d",
                k_mm,
                shape=(batch_size, seq_len, local_kv_heads, head_dim),
            )
        )
        ops.append(
            GraphOp(
                "permute_copy",
                f"{p}_k_bhsd",
                f"{p}_k_4d",
                scalar=perm_0213,
                shape=(batch_size, local_kv_heads, seq_len, head_dim),
            )
        )
        ops.append(
            GraphOp(
                "reshape_copy",
                f"{p}_v_4d",
                v_mm,
                shape=(batch_size, seq_len, local_kv_heads, head_dim),
            )
        )
        ops.append(
            GraphOp(
                "permute_copy",
                f"{p}_v_bhsd",
                f"{p}_v_4d",
                scalar=perm_0213,
                shape=(batch_size, local_kv_heads, seq_len, head_dim),
            )
        )

        ops.append(GraphOp("rotary_add", f"{p}_q_rot", f"{p}_q_bhsd", "cos", third="sin"))
        ops.append(GraphOp("rotary_add", f"{p}_k_rot", f"{p}_k_bhsd", "cos", third="sin"))

        # Scatter new K/V directly into physical Paged KV pool + run Online-Softmax Paged Decode Attention!
        ops.append(GraphOp.paged_kv_write(f"{p}_kv_written", f"{p}_k_rot", f"{p}_v_bhsd", kv_desc))
        ops.append(
            GraphOp.paged_decode_attention(f"{p}_attn_bhsd", f"{p}_q_rot", kv_desc, scale=attn_scale)
        )

        ops.append(
            GraphOp(
                "permute_copy",
                f"{p}_attn_bshd",
                f"{p}_attn_bhsd",
                scalar=perm_0213,
                shape=(batch_size, seq_len, local_q_heads, head_dim),
            )
        )
        ops.append(
            GraphOp("reshape_copy", f"{p}_attn_flat", f"{p}_attn_bshd", shape=(tokens, q_width))
        )
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_o_partial", f"{p}_attn_flat", f"{p}_o_w"))

        h_mid = f"{p}_h_mid"
        ops.append(
            GraphOp.tp_auto_residual_all_reduce(
                h_mid,
                f"{p}_o_partial",
                cur,
                comm_name,
                slot=_next_slot(),
                numel=payload,
                twoshot_threshold=twoshot_threshold,
            )
        )

        norm2 = f"{p}_post_norm_out"
        ops.append(
            GraphOp.rms_norm(norm2, h_mid, f"{p}_post_norm", eps=rms_norm_eps)
        )
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_gate", norm2, f"{p}_gate_w"))
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_up", norm2, f"{p}_up_w"))
        ops.append(GraphOp.silu(f"{p}_gate_act", f"{p}_gate"))
        ops.append(GraphOp.mul(f"{p}_mlp_hidden", f"{p}_gate_act", f"{p}_up"))
        ops.append(GraphOp("mm_rhs_transposed", f"{p}_down_partial", f"{p}_mlp_hidden", f"{p}_down_w"))

        cur = f"{p}_h_out"
        ops.append(
            GraphOp.tp_auto_residual_all_reduce(
                cur,
                f"{p}_down_partial",
                h_mid,
                comm_name,
                slot=_next_slot(),
                numel=payload,
                twoshot_threshold=twoshot_threshold,
            )
        )

    if has_final_norm:
        ops.append(GraphOp.rms_norm("final_norm_out", cur, "final_norm", eps=rms_norm_eps))
        cur = "final_norm_out"
    if has_lm_head:
        ops.append(GraphOp("mm_rhs_transposed", "logits_2d", cur, "lm_head"))
        cur = "logits_2d"

    _ = kv_width
    return ops, cur


class PendingPagedDecodeStep:
    """Handle for an in-flight multi-GPU Paged TP Decode step (enables CPU/GPU overlap scheduling)."""

    def __init__(
        self,
        *,
        bucket_graph: MultiDeviceStaticGraph,
        output_tensor: torch.Tensor,
        active_batch: int,
        bucket_batch_size: int,
        seq_len: int,
        synchronized: bool = False,
    ):
        self._bucket_graph = bucket_graph
        self._output_tensor = output_tensor
        self.active_batch = int(active_batch)
        self.bucket_batch_size = int(bucket_batch_size)
        self.seq_len = int(seq_len)
        self._synchronized = bool(synchronized)

    def wait(self) -> torch.Tensor:
        """Synchronize the multi-GPU ``CUgraphExec`` launch and return ``[active_batch, seq_len, width]``."""
        if not self._synchronized:
            self._bucket_graph.synchronize()
            self._synchronized = True
        width = int(self._output_tensor.numel()) // (self.bucket_batch_size * self.seq_len)
        return self._output_tensor.as_strided(
            (self.active_batch, self.seq_len, width),
            (self.seq_len * width, width, 1),
            int(self._output_tensor.storage_offset()),
        )


class BucketingPagedTpDecodeEngine:
    """Multi-Bucket Paged-KV TP Decode Engine with shared workspace arenas & async overlap."""

    def __init__(
        self,
        layers: Sequence[TensorParallelLayerWeights],
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        batch_buckets: Sequence[int] = (1, 2, 4, 8, 16),
        seq_len: int = 1,
        num_pages: int = 256,
        page_size: int = 16,
        max_seq_len: int = 4096,
        final_norm_weight: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        rms_norm_eps: float = 1e-6,
        devices: Sequence[int | str | torch.device] | None = None,
        communicator: TpGraphCommunicator | None = None,
        kv_pool: PagedKvPool | None = None,
        twoshot_threshold: int = 16384,
        optimize: bool = True,
        reuse_workspace: bool = True,
    ):
        if not layers:
            raise ValueError("BucketingPagedTpDecodeEngine requires at least 1 layer")
        buckets = tuple(sorted({int(b) for b in batch_buckets}))
        if not buckets or buckets[0] < 1:
            raise ValueError("batch_buckets must contain positive integers")
        max_bucket = buckets[-1]

        dtype = layers[0].q_proj_weight.dtype
        hidden_size = int(layers[0].q_proj_weight.shape[1])
        has_qkv_bias = layers[0].q_proj_bias is not None
        if num_heads * head_dim != hidden_size:
            raise ValueError(f"num_heads * head_dim ({num_heads * head_dim}) != hidden_size ({hidden_size})")

        slots_per_bucket = 2 * len(layers)
        total_slots = max(slots_per_bucket * len(buckets), 16)
        max_payload = max_bucket * seq_len * hidden_size

        own_comm = communicator is None
        if communicator is None:
            communicator = TpGraphCommunicator.from_devices(
                devices,
                max_elements=max(max_payload, 1024),
                num_slots=total_slots,
            )
        world_size = communicator.world_size
        if num_heads % world_size != 0:
            if own_comm:
                communicator.close()
            raise ValueError(f"num_heads ({num_heads}) must be divisible by TP world_size ({world_size})")

        local_q_heads = num_heads // world_size
        local_kv_heads = (num_kv_heads // world_size) if num_kv_heads >= world_size else 1

        own_kv_pool = kv_pool is None
        if kv_pool is None:
            kv_pool = PagedKvPool(
                num_layers=len(layers),
                num_pages=num_pages,
                page_size=page_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_batch_size=max_bucket,
                max_seq_len=max_seq_len,
                devices=communicator.devices,
                dtype=dtype,
            )

        self.buckets = buckets
        self.max_batch_size = max_bucket
        self.seq_len = int(seq_len)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.local_q_heads = local_q_heads
        self.local_kv_heads = local_kv_heads
        self.twoshot_threshold = int(twoshot_threshold)
        self.communicator = communicator
        self.kv_pool = kv_pool
        self._own_comm = own_comm
        self._own_kv_pool = own_kv_pool
        self._closed = False
        self._lock = RLock()

        self._workspace_pools: list[GraphWorkspacePool] = []
        self._bucket_graphs: dict[int, MultiDeviceStaticGraph] = {}
        self._bucket_inputs: dict[int, list[dict[str, torch.Tensor]]] = {}
        self._bucket_output_names: dict[int, str] = {}
        self._bucket_allreduce_modes: dict[int, str] = {}

        try:
            from ._graph import GraphWorkspacePool

            # 1. Shard weights ONCE per rank GPU and share across all batch-size buckets!
            shared_rank_weights: list[dict[str, torch.Tensor]] = []
            for rank, dev_idx in enumerate(communicator.devices):
                dev = torch.device("ruda", dev_idx)
                self._workspace_pools.append(GraphWorkspacePool(dev))
                w_map: dict[str, torch.Tensor] = {
                    "comm": communicator.comm_tensor(rank),
                    "cos": torch.ones((1, 1, seq_len, head_dim), dtype=dtype).to(device=dev),
                    "sin": torch.zeros((1, 1, seq_len, head_dim), dtype=dtype).to(device=dev),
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
                        w_map[f"{p}_{key}"] = val
                    w_map[f"{p}_kv_desc"] = kv_pool.kv_descriptor(rank, l_idx)
                if final_norm_weight is not None:
                    w_map["final_norm"] = final_norm_weight.detach().contiguous().to(device=dev)
                if lm_head_weight is not None:
                    w_map["lm_head"] = lm_head_weight.detach().contiguous().to(device=dev)
                shared_rank_weights.append(w_map)
            self._shared_rank_weights = shared_rank_weights

            # 2. Build buckets from LARGEST to SMALLEST so GraphWorkspacePool allocates each slab ONCE!
            for b_idx_rev, bucket_b in enumerate(reversed(self.buckets)):
                bucket_idx = len(self.buckets) - 1 - b_idx_rev
                slot_base = bucket_idx * slots_per_bucket
                for _ in range(slots_per_bucket):
                    communicator.allocate_slot(bucket_b * seq_len * hidden_size)

                nodes, out_name = build_paged_tp_decode_graph_ops(
                    num_layers=len(layers),
                    batch_size=bucket_b,
                    seq_len=seq_len,
                    hidden_size=hidden_size,
                    local_q_heads=local_q_heads,
                    local_kv_heads=local_kv_heads,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                    has_qkv_bias=has_qkv_bias,
                    has_final_norm=final_norm_weight is not None,
                    has_lm_head=lm_head_weight is not None,
                    slot_offset=slot_base,
                    twoshot_threshold=twoshot_threshold,
                )

                rank_bindings: list[dict[str, torch.Tensor]] = []
                for rank, dev_idx in enumerate(communicator.devices):
                    dev = torch.device("ruda", dev_idx)
                    b_map = dict(shared_rank_weights[rank])
                    b_map["hidden"] = torch.zeros(
                        (bucket_b * seq_len, hidden_size), dtype=dtype
                    ).to(device=dev)
                    rank_bindings.append(b_map)

                graph = MultiDeviceStaticGraph.build_symmetric(
                    rank_bindings,
                    nodes,
                    outputs=(out_name,),
                    communicator=communicator,
                    optimize=optimize,
                    reuse_workspace=reuse_workspace,
                    infer_dependencies=True,
                    workspace_pools=self._workspace_pools,
                )
                self._bucket_graphs[bucket_b] = graph
                self._bucket_inputs[bucket_b] = rank_bindings
                self._bucket_output_names[bucket_b] = out_name
                self._bucket_allreduce_modes[bucket_b] = (
                    "twoshot" if (bucket_b * seq_len * hidden_size) > twoshot_threshold else "oneshot"
                )
        except Exception:
            self.close()
            raise

    def select_bucket(self, active_batch_size: int) -> int:
        if not 1 <= active_batch_size <= self.max_batch_size:
            raise ValueError(
                f"active_batch_size ({active_batch_size}) exceeds max configured bucket ({self.max_batch_size})"
            )
        for b in self.buckets:
            if b >= active_batch_size:
                return b
        return self.buckets[-1]

    def submit_step(
        self,
        hidden: torch.Tensor,
        seq_ids: Sequence[int],
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        append_new_tokens: bool = True,
        eager: bool = False,
    ) -> PendingPagedDecodeStep:
        """Stage batch inputs + Paged KV metadata and asynchronously launch the bucketed TP CUDA Graph."""
        with self._lock:
            if self._closed:
                raise RuntimeError("BucketingPagedTpDecodeEngine is closed")
            active_batch = len(seq_ids)
            if tuple(hidden.shape) != (active_batch, self.seq_len, self.hidden_size):
                raise ValueError(
                    f"hidden shape {tuple(hidden.shape)} != expected {(active_batch, self.seq_len, self.hidden_size)}"
                )
            bucket_b = self.select_bucket(active_batch)

            if append_new_tokens:
                for sid in seq_ids:
                    self.kv_pool.append_tokens(sid, self.seq_len)
            self.kv_pool.stage_batch_metadata(seq_ids, bucket_batch_size=bucket_b)

            padded_cpu = torch.zeros(
                (bucket_b * self.seq_len, self.hidden_size), dtype=hidden.dtype
            )
            padded_cpu[: active_batch * self.seq_len].copy_(
                hidden.detach().to(device="cpu").reshape(active_batch * self.seq_len, self.hidden_size)
            )

            cos_flat = (
                cos.reshape(1, 1, self.seq_len, self.head_dim).contiguous()
                if cos is not None
                else None
            )
            sin_flat = (
                sin.reshape(1, 1, self.seq_len, self.head_dim).contiguous()
                if sin is not None
                else None
            )
            if cos_flat is not None or sin_flat is not None:
                for w_map in self._shared_rank_weights:
                    if cos_flat is not None:
                        w_map["cos"].copy_(cos_flat)
                    if sin_flat is not None:
                        w_map["sin"].copy_(sin_flat)

            for rank_b in self._bucket_inputs[bucket_b]:
                rank_b["hidden"].copy_(padded_cpu)

            b_graph = self._bucket_graphs[bucket_b]
            outputs = b_graph.run_eager() if eager else b_graph.replay()
            out0 = outputs[0][self._bucket_output_names[bucket_b]]
            return PendingPagedDecodeStep(
                bucket_graph=b_graph,
                output_tensor=out0,
                active_batch=active_batch,
                bucket_batch_size=bucket_b,
                seq_len=self.seq_len,
                synchronized=False,
            )

    def step(
        self,
        hidden: torch.Tensor,
        seq_ids: Sequence[int],
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        append_new_tokens: bool = True,
        eager: bool = False,
    ) -> torch.Tensor:
        return self.submit_step(
            hidden,
            seq_ids,
            cos=cos,
            sin=sin,
            append_new_tokens=append_new_tokens,
            eager=eager,
        ).wait()

    @property
    def info(self) -> dict[str, Any]:
        return {
            "world_size": self.communicator.world_size,
            "devices": tuple(f"ruda:{d}" for d in self.communicator.devices),
            "buckets": self.buckets,
            "bucket_allreduce_modes": dict(self._bucket_allreduce_modes),
            "shared_workspace_bytes_per_rank": tuple(p.reserved_bytes for p in self._workspace_pools),
            "shared_workspace_slabs_per_rank": tuple(p.num_slabs for p in self._workspace_pools),
            "available_kv_pages": self.kv_pool.available_pages,
            "num_kv_pages": self.kv_pool.num_pages,
            "page_size": self.kv_pool.page_size,
            "nodes_per_bucket": {b: g.graphs[0].info["nodes"] for b, g in self._bucket_graphs.items()},
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for g in self._bucket_graphs.values():
                g.close()
            self._bucket_graphs.clear()
            for p in self._workspace_pools:
                p.close()
            self._workspace_pools.clear()
            if self._own_kv_pool and self.kv_pool is not None:
                self.kv_pool.close()
            if self._own_comm and self.communicator is not None:
                self.communicator.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
